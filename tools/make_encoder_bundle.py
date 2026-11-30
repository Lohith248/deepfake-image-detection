"""Build-time tool (not needed for inference): merge a trained encoder checkpoint (source-encoders/train_enc.py, schema
'encoder-member-v1') with its base weights into the single shipped file read by deepfake_encoders.load_encoder.
Needs train_enc.py's directory on PYTHONPATH and the base weights in the local Hugging Face cache (the same cache the training run used).
Usage: python make_encoder_bundle.py --member E1 --checkpoint runs/E1_all/checkpoint.pt --summary runs/E1_all/summary.json --out E1_clip_vit_l14.pt"""
import argparse, hashlib, json
import torch
import train_enc as T


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''): h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True, choices=['E1', 'E2']); ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--summary', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False); summ = json.load(open(a.summary))
    if ck['schema'] != 'encoder-member-v1' or ck['member'] != a.member or ck['timm_id'] != T.MEMBERS[a.member]['timm_id']: raise ValueError('checkpoint/member mismatch')
    if sha256(a.checkpoint) != summ['checkpoint_sha256']: raise ValueError('checkpoint hash differs from its summary.json')
    model = T.EncoderMember(a.member, pretrained=True)
    res = model.load_state_dict(ck['trainable_state'], strict=False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if res.unexpected_keys or set(ck['trainable_state']) != trainable: raise ValueError('trainable_state keys do not match the model')
    sd = {k: v.detach().cpu().float().contiguous() for k, v in model.state_dict().items()}
    meta = dict(schema='final-v4-encoder-1', member=a.member, timm_id=ck['timm_id'], timm_kwargs=ck['timm_kwargs'], timm_version=summ['timm'], tuning=ck['tuning'],
                feat_l2=T.MEMBERS[a.member]['feat_l2'], input_size=224, input_normalization='imagenet', fit=str(ck['fold']), recipe=ck['recipe'],
                source_checkpoint_sha256=summ['checkpoint_sha256'], base_weights_file=summ['base_weights_file'], base_weights_sha256=summ['base_weights_sha256'],
                base_weights_bytes=summ['base_weights_bytes'], training_images=summ['fit_images'])
    torch.save({'metadata_json': json.dumps(meta), 'state_dict': sd}, a.out)
    print(json.dumps(dict(out=a.out, sha256=sha256(a.out), tensors=len(sd))))


if __name__ == '__main__': main()

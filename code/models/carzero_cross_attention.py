"""Paired T2I/I2T: final cross-attention output before query addition and FFN."""
import torch
import torch.nn.functional as F

class CrossAttn:
    def __init__(self, model):
        self.model=model
        self.output=None
        self.handle=model.fusion_module.decoder.layers[-1].multihead_attn.register_forward_hook(self.capture)

    def capture(self,module,args,result):
        self.output=result[0]

    def close(self):
        self.handle.remove()

    @torch.inference_mode()
    def __call__(self, images, tokens):
        # Exactly one corresponding text per image in the batch.
        il,ig=self.model.image_encoder_forward(images)
        tl,tg,_=self.model.text_encoder_forward(*(tokens[k] for k in ('caption_ids','attention_mask','token_type_ids')))
        return self.encoded(il,ig,tl,tg,tokens['attention_mask'])

    @torch.inference_mode()
    def encoded(self,il,ig,tl,tg,attention_mask):
        assert len(ig)==len(tg)
        fusion=self.model.fusion_module
        im=torch.cat((ig[:,None],il.flatten(2).transpose(1,2)),1)
        tm=torch.cat((tg[:,None],tl.flatten(2).transpose(1,2)),1)
        mask=~torch.cat((torch.ones((len(tg),1),device=tg.device,dtype=torch.bool),attention_mask.bool()),1)
        # Original TQN_Model.forward passes memory_key_padding_mask=None in both directions.
        result=[]
        for query,memory,padding in [(tg,im,None),(ig,tm,None)]:
            self.output=None
            fusion.decoder(fusion.decoder_norm(query[None]),fusion.decoder_norm(memory.transpose(0,1)),memory_key_padding_mask=padding)
            assert self.output.shape==(1,len(ig),ig.shape[-1])
            result.append(F.normalize(self.output[0],dim=-1))
        return tuple(result)

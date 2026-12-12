"""MedKLIP T2I: final attention output before query addition, FFN and final norm."""
import torch
import torch.nn.functional as F

class CrossAttn:
    def __init__(self,model):
        self.model=model
        self.output=None
        self.handle=model.decoder.layers[-1].multihead_attn.register_forward_hook(self.capture)

    def capture(self,module,args,result):self.output=result[0]

    @torch.inference_mode()
    def text(self,tokens):
        return self.model.disease_embedding_layer(self.model.text_encoder(**tokens).last_hidden_state[:,0])

    @torch.inference_mode()
    def encoded(self,image_patches,query):
        assert len(image_patches)==len(query)
        self.output=None
        self.model.decoder(query[None],image_patches.transpose(0,1),memory_key_padding_mask=None,pos=None,query_pos=None)
        assert self.output.shape==(1,len(query),256)
        return F.normalize(self.output[0],dim=-1)

    def close(self):self.handle.remove()

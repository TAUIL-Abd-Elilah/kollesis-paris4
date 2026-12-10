"""Load the frozen DINOVOL teacher backbone without vc_reader (stubbed: only used by readers/augmentations, not the model)."""
import sys,types,torch
for m in ('vc_reader','vc_reader.reader','vc_reader.transforms'):
    mod=types.ModuleType(m);mod.__file__=m+'.py'
    def _ga(n):
        if n.startswith('__'):raise AttributeError(n)
        return type(n,(),{'__init__':lambda s,*a,**k:None})
    mod.__getattr__=_ga;sys.modules[m]=mod
sys.modules['vc_reader'].reader=sys.modules['vc_reader.reader'];sys.modules['vc_reader'].transforms=sys.modules['vc_reader.transforms']
sys.path.insert(0,'D:/Kollesis/ext/villa_main/dinovol')
from dinovol_2.eval import napari_visualizer as nv
CK='C:/WindInf/kol_d1/teacher_305k.pt'
def load(device='cpu'):
    ck=torch.load(CK,map_location='cpu',weights_only=True)
    mc=nv._extract_model_config(ck);dc=nv._extract_dataset_config(ck)
    sd,br=nv._extract_backbone_state_dict(ck,preferred_branch='teacher')
    bb=nv.build_backbone(mc);bb.load_state_dict(sd,strict=True);bb=bb.to(device).eval()
    return bb,mc,dc,br
if __name__=='__main__':
    bb,mc,dc,br=load()
    print('branch',br);print('model',{k:mc[k] for k in sorted(mc) if not isinstance(mc[k],(dict,list)) or k in('patch_size','global_crops_size')})
    print('data',{k:dc.get(k) for k in('normalization_scheme','intensity_properties','patch_size','crop_size')})
    print('params',sum(p.numel() for p in bb.parameters())/1e6)

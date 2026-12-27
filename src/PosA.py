# PosA model
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
from .utils import NestedTensor, nested_tensor_from_tensor_list, lower_config
from .models.detector import build_detector
from .models.descriptor import build_descriptor
from .models.soft_detect import SoftDetect
from .models.interpolator import InterpolateSparse2d
from .config.default import get_cfg_defaults

class PosA(nn.Module):

    def __init__(self, detector, descriptor, detection_threshold=0.5, top_k=4096):
        super().__init__()
        self.detector = detector
        self.descriptor = descriptor
        self.interpolator = InterpolateSparse2d('bicubic')
        self.detection_threshold = detection_threshold
        self.top_k = top_k
        self.register_buffer('_device_ref', torch.empty(0), persistent=False)
        self.softdetect = None
        self.stride = descriptor.stride

    @property
    def device(self) -> torch.device:
        return self._device_ref.device

    def to(self, *args, **kwargs):  # type: ignore[override]
        result = super().to(*args, **kwargs)
        if result.softdetect is not None:
            result.softdetect = result.softdetect.to(result.device)
        return result

    def train(self, mode=True):
        super().train(mode)
        
    def eval(self):
        self.set_softdetect(self.top_k, self.detection_threshold)
        super().eval()
        
    def forward(self, samples: NestedTensor, detector_only: bool = False):
        
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)

        if getattr(self.detector, 'uses_descriptor_features', False):
            feats = self.descriptor(samples)
            scoremap = self.detector(feats, samples.tensors.shape[-2:])
            if detector_only:
                return scoremap
            return feats, scoremap

        scoremap = self.detector(samples)
        
        if detector_only:
            return scoremap

        feats = self.descriptor(samples)
        
        return feats, scoremap
    
    def set_softdetect(self, top_k=4096, scores_th=0.01):
        self.softdetect = SoftDetect(radius=2, top_k=top_k, scores_th=scores_th).to(self.device)
    
    
    @torch.inference_mode()
    def extract(self, x):
        if self.softdetect is None:
            self.set_softdetect(top_k=self.top_k, scores_th=self.detection_threshold)
        
        x, rh1, rw1 = self.preprocess_tensor(x)
        x = x.to(self.device).float()
        B, _, _H1, _W1 = x.shape
        M1, K1 = self.forward(x)
        M1 = F.normalize(M1, dim=1)
        
        keypoints, kptscores, scoredispersitys = self.softdetect(K1, normalized_coordinates=False)
        
        keypoints = torch.vstack([keypoints[b].unsqueeze(0) for b in range(B)])
        kptscores = torch.vstack([kptscores[b].unsqueeze(0) for b in range(B)])
        
        feats = self.interpolator(M1, keypoints, H = _H1, W = _W1)
        
        feats = F.normalize(feats, dim=-1)
		
        # Correct kpt scale
        keypoints = keypoints * torch.tensor([rw1,rh1], device=keypoints.device).view(1, -1)

        return [  
                    {'keypoints': keypoints[b],
                    'scores': kptscores[b],
                    'descriptors': feats[b]} for b in range(B) 
                ]	
        
    @torch.inference_mode()
    def extract_3rd_party(self, x, model='aliked'):
        """
        one image per batch
        """
        x, rh1, rw1 = self.preprocess_tensor(x)
        B, _, _H1, _W1 = x.shape
        if model == 'aliked':
            from third_party import extract_aliked_kpts
            img = x
            mkpts, scores = extract_aliked_kpts(img, self.device)
        else:
            raise ValueError('Unknown model')
    
        M1 = self.descriptor(x)
        M1 = F.normalize(M1, dim=1)
        
        if mkpts.shape[1] > self.top_k:
            idx = torch.argsort(scores, descending=True)[0][:self.top_k]
            mkpts = mkpts[:,idx]
            scores = scores[:,idx]

        feats = self.interpolator(M1, mkpts, H = _H1, W = _W1)
        feats = F.normalize(feats, dim=-1)
        mkpts = mkpts * torch.tensor([rw1,rh1], device=mkpts.device).view(1, 1, -1)
        
        return [  
				   {'keypoints': mkpts[b],
                    'scores': scores[b],
					'descriptors': feats[b]} for b in range(B) 
			   ]
        
        

    def preprocess_tensor(self, x):
        """ Guarantee that image is divisible by 32 to avoid aliasing artifacts. """
        if isinstance(x, np.ndarray) and len(x.shape) == 3:
            x = torch.tensor(x).permute(2,0,1)[None]
        x = x.to(self.device).float()

        H, W = x.shape[-2:]

        _H, _W = (H//32) * 32, (W//32) * 32

        rh, rw = H/_H, W/_W

        x = F.interpolate(x, (_H, _W), mode='bilinear', align_corners=False)
        return x, rh, rw


def _lower_mapping(config):
    if isinstance(config, dict):
        return {k.lower(): _lower_mapping(v) for k, v in config.items()}
    return lower_config(config)


def _normalize_model_config(config):
    """Accept current and legacy RDD model dictionaries without changing weights."""
    config = _lower_mapping(config)
    if not isinstance(config, dict):
        raise TypeError("Model configuration must be a mapping")
    if 'descriptor' not in config:
        if 'posa' in config and 'rdd' in config:
            raise ValueError("Specify POSA or legacy RDD, not both")
        config = config.get('posa', config.get('rdd', config))
    config = dict(config)
    if 'descriptor' in config:
        descriptor = dict(config['descriptor'])
        if descriptor.pop('use_deformable_transformer', False):
            raise ValueError("This checkpoint/config uses the removed deformable transformer; it requires the original architecture.")
        for key in ('num_encoder_layers', 'nheads', 'dropout', 'activation', 'dim_feedforward', 'enc_n_points'):
            descriptor.pop(key, None)
        old_dim = descriptor.pop('d_model', None)
        if old_dim is not None:
            if 'feature_dim' in descriptor and descriptor['feature_dim'] != old_dim:
                raise ValueError("Conflicting feature_dim and legacy d_model")
            descriptor['feature_dim'] = old_dim
        config['descriptor'] = descriptor
    return config


def _upper_mapping(value):
    if isinstance(value, dict):
        return {key.upper(): _upper_mapping(item) for key, item in value.items()}
    return value


def _resolve_build_config(config=None, config_file=None):
    if config is not None and config_file is not None:
        raise ValueError("Pass either 'config' or 'config_file', not both.")

    if config_file is not None:
        config = config_file

    if config is None:
        default_cfg = get_cfg_defaults()
        return lower_config(default_cfg)['posa']

    if isinstance(config, (str, Path)):
        cfg = get_cfg_defaults()
        import yaml
        from yacs.config import CfgNode
        with Path(config).open('r', encoding='utf-8') as file:
            raw = yaml.safe_load(file) or {}
        model_config = _normalize_model_config(raw)
        cfg.merge_from_other_cfg(CfgNode({'POSA': _upper_mapping(model_config)}))
        return lower_config(cfg)['posa']

    return _normalize_model_config(config)


def build(config=None, weights=None, config_file=None):
    """Build a PosA model; legacy non-transformer RDD checkpoints remain compatible."""
    checkpoint = None
    if weights is not None:
        checkpoint = torch.load(weights, map_location='cpu')
        if config is None and config_file is None and isinstance(checkpoint, dict):
            hyper_parameters = checkpoint.get('hyper_parameters', {})
            checkpoint_config = hyper_parameters.get('model_config')
            if checkpoint_config is not None:
                config = checkpoint_config

        state = checkpoint.get('state_dict', checkpoint.get('model', checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        if isinstance(state, dict) and any(k.startswith(('descriptor.transformer.', 'model.descriptor.transformer.')) for k in state):
            raise ValueError('This checkpoint contains deformable-transformer weights and requires the original architecture.')

    config = _resolve_build_config(config=config, config_file=config_file)
    if checkpoint is not None:
        # A complete checkpoint provides the trained backbone; do not download
        # classification weights that will immediately be overwritten.
        config = dict(config)
        config['descriptor'] = dict(config['descriptor'])
        config['descriptor']['pretrain_backbone'] = False

    descriptor = build_descriptor(config['descriptor'])
    detector_config = dict(config['detector'])
    if detector_config.get('type', 'legacy') == 'shared_descriptor':
        detector_config.setdefault('input_dim', descriptor.hidden_dim)
    detector = build_detector(detector_config)
    model = PosA(
        detector, 
        descriptor, 
        detection_threshold=config['detection_thr'], 
        top_k=config['top_k']
    )

    if checkpoint is not None:
        state = checkpoint
        if isinstance(state, dict):
            if 'model' in state:
                state = state['model']
            elif 'state_dict' in state:
                state = state['state_dict']
                # if keys start with model. remove it
                if list(state.keys())[0].startswith('model.'):
                    state = {k[len('model.'):]: v for k, v in state.items()}
        incompatible = model.load_state_dict(state, strict=False)
        # Older checkpoints contain only this removed auxiliary head.  Keep
        # them usable while preserving strict loading for every remaining key.
        unexpected = [
            key for key in incompatible.unexpected_keys
            if not key.startswith('descriptor.matchibility_head.')
        ]
        if incompatible.missing_keys or unexpected:
            raise RuntimeError(
                'Checkpoint is incompatible with the current PosA architecture: '
                f'missing={incompatible.missing_keys}, unexpected={unexpected}'
            )
    return model

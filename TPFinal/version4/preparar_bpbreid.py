"""Exporta los descriptores de BPBreID Occluded-Duke para version4."""

import argparse
from collections import OrderedDict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PartesHRNet(nn.Module):
    """Cabezal de inferencia BPBreID con atención aprendida y pooling GWAP."""

    def __init__(self, hrnet, cfg, pesos):
        super().__init__()
        self.backbone_appearance_feature_extractor = hrnet.hrnet32(
            num_classes=1, pretrained=False, enable_dim_reduction=cfg.dim_reduce == 'before_pooling',
            dim_reduction_channels=cfg.dim_reduce_output)
        canales = self.backbone_appearance_feature_extractor.feature_dim
        self.before_pooling_dim_reduce = nn.Identity()
        clave = 'before_pooling_dim_reduce.layers.0.weight'
        if cfg.dim_reduce == 'before_and_after_pooling':
            salida = pesos[clave].shape[0]
            self.before_pooling_dim_reduce = nn.ModuleDict({'layers': nn.Sequential(
                nn.Conv2d(canales, salida, 1), nn.BatchNorm2d(salida), nn.ReLU())})
            canales = salida
        self.pixel_classifier = nn.Sequential()
        self.pixel_classifier.add_module('bn', nn.BatchNorm2d(canales))
        self.pixel_classifier.add_module('classifier', nn.Conv2d(canales, cfg.masks.parts_num + 1, 1))
        self.parts_after_pooling_dim_reduce = nn.Identity()
        clave = 'parts_after_pooling_dim_reduce.layers.0.weight'
        if cfg.dim_reduce in ('after_pooling', 'after_pooling_with_dropout', 'before_and_after_pooling'):
            salida = pesos[clave].shape[0]
            self.parts_after_pooling_dim_reduce = nn.ModuleDict({'layers': nn.Sequential(
                nn.Linear(canales, salida), nn.BatchNorm1d(salida), nn.ReLU())})
        self.visibilidad_binaria = cfg.testing_binary_visibility_score
        self.load_state_dict({clave: pesos[clave] for clave in self.state_dict()})

    def forward(self, imagenes):
        mapa = self.backbone_appearance_feature_extractor(imagenes)
        if isinstance(self.before_pooling_dim_reduce, nn.ModuleDict):
            mapa = self.before_pooling_dim_reduce['layers'](mapa)
        probabilidades = self.pixel_classifier(mapa).softmax(dim=1)
        mascaras = probabilidades[:, 1:].flatten(2)
        if self.visibilidad_binaria:
            etiquetas = probabilidades.argmax(dim=1).flatten(1)
            partes = torch.arange(1, probabilidades.shape[1], device=mapa.device)
            visibles = (etiquetas[:, None] == partes[None, :, None]).any(dim=2)
        else:
            visibles = mascaras.amax(dim=2) >= .5
        descriptores = mascaras @ mapa.flatten(2).transpose(1, 2)
        descriptores = descriptores / mascaras.sum(dim=2, keepdim=True).clamp_min(1e-6)
        if isinstance(self.parts_after_pooling_dim_reduce, nn.ModuleDict):
            n, k, d = descriptores.shape
            descriptores = self.parts_after_pooling_dim_reduce['layers'](descriptores.view(n * k, d))
            descriptores = descriptores.view(n, k, -1)
        return F.normalize(descriptores, dim=2), visibles


def exportar(origen, checkpoint, salida):
    # Leer la configuración serializada como datos; YACS se usa en la implementación de HRNet.
    from numpy.core.multiarray import scalar

    spec = spec_from_file_location('bpbreid_hrnet_origen', origen / 'torchreid/models/hrnet.py')
    hrnet = module_from_spec(spec)
    spec.loader.exec_module(hrnet)
    tipos = [(OrderedDict, 'yacs.config.CfgNode'), (scalar, 'numpy.core.multiarray.scalar'), np.dtype,
             type(np.dtype('float64')), type(np.dtype('float32'))]
    with torch.serialization.safe_globals(tipos):
        datos = torch.load(checkpoint, map_location='cpu', weights_only=True)
    datos_cfg = datos['config']['data']
    modelo_cfg = SimpleNamespace(**datos['config']['model']['bpbreid'])
    modelo_cfg.masks = SimpleNamespace(**modelo_cfg.masks)
    if (list(datos_cfg['sources']) != ['occluded_duke'] or (datos_cfg['height'], datos_cfg['width']) != (384, 128)
            or modelo_cfg.backbone != 'hrnet32' or modelo_cfg.pooling != 'gwap'
            or modelo_cfg.normalization != 'identity' or not modelo_cfg.learnable_attention_enabled):
        raise ValueError('Se requieren los pesos oficiales BPBreID HRNet-W32 de Occluded-Duke.')
    pesos = {clave.removeprefix('module.'): valor for clave, valor in datos['state_dict'].items()}
    modelo = PartesHRNet(hrnet, modelo_cfg, pesos).eval()
    with torch.no_grad():
        exportado = torch.jit.trace(modelo, torch.zeros(1, 3, 384, 128), check_trace=False)
        exportado = torch.jit.freeze(exportado)
        lote = torch.rand(2, 3, 384, 128)
        for obtenido, esperado in zip(exportado(lote), modelo(lote)):
            torch.testing.assert_close(obtenido, esperado)
    temporal = salida.with_suffix('.tmp')
    exportado.save(str(temporal))
    temporal.replace(salida)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origen', required=True, type=Path, help='Carpeta del repositorio oficial BPBreID')
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--salida', default=Path(__file__).parent / 'modelos/bpbreid_occluded_duke_hrnet32.pt', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    exportar(args.origen, args.checkpoint, args.salida)
    print(f'Modelo exportado a {args.salida}')

"""Load the two pretrained encoders independently of the task heads."""
import torch
from .unizyme import EnzymeEncoder, ModelConfig


def load_unizyme(path='checkpoints/unizyme_encoder.pt', device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = EnzymeEncoder(ModelConfig(**checkpoint['config']))
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()


def load_unimol2(path='checkpoints/unimol2_84m.pt', device='cpu'):
    from zympro.models.trainable_unimol2 import TrainableUniMol2ReactantEncoder
    wrapper = TrainableUniMol2ReactantEncoder(
        checkpoint_path=path, unimol2_repo_dir=None, unicore_repo_dir=None,
        model_size='84m', train_last_n_layers=0, train_embeddings=False)
    return wrapper.model.to(device).eval()

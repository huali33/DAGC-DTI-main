import torch
import torch.nn as nn
from rdkit import Chem
from typing import List, Union

from DAGC.args import TrainArgs
from DAGC.features import BatchMolGraph
from DAGC.nn_utils import initialize_weights
from DAGC.features.featurization import get_atom_fdim
from DAGC.models.model import MultiScaleGraphEncoder, MultiScaleSequenceEncoder


class GraphCLOnlyModel(nn.Module):
    """Only use pretrained GraphCL representations; no multi-scale encoders."""

    def __init__(self, args: TrainArgs, featurizer: bool = False):
        super().__init__()
        self.classification = args.dataset_type == 'classification'
        self.multiclass = args.dataset_type == 'multiclass'
        self.featurizer = featurizer

        fusion_dim = 2 * args.graphcl_dim
        self.fc1 = nn.Linear(fusion_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 1)
        self.dropout = nn.Dropout(0.1)
        self.act = nn.LeakyReLU()

        if self.classification:
            self.sigmoid = nn.Sigmoid()
        if self.multiclass:
            self.multiclass_softmax = nn.Softmax(dim=2)

        initialize_weights(self)

    def fingerprint(self, *args, **kwargs):
        raise NotImplementedError("GraphCLOnlyModel does not expose molecular fingerprints.")

    def forward(self,
                batch: Union[List[List[str]], List[List[Chem.Mol]], List[List[BatchMolGraph]], List[BatchMolGraph]],
                kmer_tensor: torch.Tensor = None,
                smiles_tensor: torch.Tensor = None,
                sequence_tensor: torch.Tensor = None,
                drug_rep: torch.Tensor = None,
                pro_rep: torch.Tensor = None):

        device = next(self.parameters()).device
        pair = torch.cat((drug_rep.to(device), pro_rep.to(device)), dim=1)
        x = self.dropout(self.act(self.fc1(pair)))
        x = self.dropout(self.act(self.fc2(x)))
        x = self.act(self.fc3(x))
        return self.fc4(x)


class MultiScaleOnlyModel(nn.Module):
    """Use only multi-scale graph and sequence encoders; no GraphCL embeddings."""

    def __init__(self, args: TrainArgs, featurizer: bool = False):
        super().__init__()
        self.classification = args.dataset_type == 'classification'
        self.multiclass = args.dataset_type == 'multiclass'
        self.featurizer = featurizer

        self.embedding_xt = nn.Embedding(args.vocab_size, args.prot_hidden * 2)
        graph_atom_dim = get_atom_fdim(overwrite_default_atom=args.overwrite_default_atom_features)
        self.graph_encoder = MultiScaleGraphEncoder(graph_atom_dim, args.hidden_size, dropout=args.dropout)
        self.sequence_encoder = MultiScaleSequenceEncoder(
            in_channels=args.prot_hidden * 2,
            hidden_dim=args.hidden_size,
            kernel_sizes=(3, 5, 7),
            dropout=args.dropout
        )

        fusion_dim = 2 * args.hidden_size
        self.fc1 = nn.Linear(fusion_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 1)
        self.dropout = nn.Dropout(0.1)
        self.act = nn.LeakyReLU()

        if self.classification:
            self.sigmoid = nn.Sigmoid()
        if self.multiclass:
            self.multiclass_softmax = nn.Softmax(dim=2)

        initialize_weights(self)

    def fingerprint(self,
                    batch: Union[List[List[str]], List[List[Chem.Mol]], List[List[BatchMolGraph]], List[BatchMolGraph]],
                    features_batch=None,
                    atom_descriptors_batch=None):
        device = next(self.parameters()).device
        mol_batch = batch[0] if isinstance(batch, list) else batch
        return self.graph_encoder(mol_batch, device)

    def forward(self,
                batch: Union[List[List[str]], List[List[Chem.Mol]], List[List[BatchMolGraph]], List[BatchMolGraph]],
                kmer_tensor: torch.Tensor = None,
                smiles_tensor: torch.Tensor = None,
                sequence_tensor: torch.Tensor = None,
                drug_rep: torch.Tensor = None,
                pro_rep: torch.Tensor = None):

        device = next(self.parameters()).device
        sequence_tensor = sequence_tensor.to(device)
        embedded_xt = self.embedding_xt(sequence_tensor).permute(0, 2, 1)
        seq = self.sequence_encoder(embedded_xt)

        mol_batch = batch[0] if isinstance(batch, list) else batch
        drug = self.graph_encoder(mol_batch, device)

        pair = torch.cat((drug, seq), dim=1)
        x = self.dropout(self.act(self.fc1(pair)))
        x = self.dropout(self.act(self.fc2(x)))
        x = self.act(self.fc3(x))
        return self.fc4(x)

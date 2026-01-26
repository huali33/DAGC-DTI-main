import threading
from collections import OrderedDict
from random import Random
from typing import Dict, Iterable, Iterator, List, Optional, Union, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from rdkit import Chem
from rdkit import DataStructs
from .scaler import StandardScaler
from DAGC.features import BatchMolGraph, MolGraph
from DAGC.features import is_explicit_h, is_reaction
from DAGC.rdkit import make_mol
from rdkit.Chem import AllChem
from collections import defaultdict

CACHE_GRAPH = True
SMILES_TO_GRAPH: Dict[str, MolGraph] = {}
dict_sequence = defaultdict(lambda: 0)
dict_smiles = defaultdict(lambda: 0)
smiles_len = 60
sequence_len = 500
_SEQ_VOCAB_META: Dict[str, Union[int, Dict[int, Tuple[int, int]]]] = {
    "max_index": 0,
    "offsets": {}
}
_SMILES_VOCAB_SIZE: int = 0


def reset_global_vocabs() -> None:
    """Reset global vocabularies to padding-only defaults (useful for tests)."""
    global dict_sequence, dict_smiles, _SEQ_VOCAB_META, _SMILES_VOCAB_SIZE
    dict_sequence = defaultdict(lambda: 0)
    dict_smiles = defaultdict(lambda: 0)
    _SEQ_VOCAB_META = {"max_index": 0, "offsets": {}}
    _SMILES_VOCAB_SIZE = 0


def build_kmer_vocab(
        sequences: Iterable[str],
        k: Union[int, Iterable[int]] = (1, 2, 3)
) -> Tuple[Dict[str, int], Dict[str, Union[int, Dict[int, Tuple[int, int]]]]]:
    """
    Build a deterministic k-mer vocabulary for provided sequences.

    Returns
    -------
    vocab : Dict[str, int]
        Mapping from k-mer token to index (>=1). Index 0 is reserved for padding.
    meta : Dict
        Contains 'offsets' per k (start, end) and 'max_index' (largest assigned index).
    """
    if isinstance(k, int):
        k_values = list(range(1, k + 1))
    else:
        k_values = sorted({int(kk) for kk in k if int(kk) > 0})
    vocab: Dict[str, int] = {}
    offsets: Dict[int, Tuple[int, int]] = {}
    next_idx = 1

    for length in k_values:
        tokens = set()
        for seq in sequences:
            if not seq:
                continue
            seq_up = str(seq).upper()
            if len(seq_up) < length:
                continue
            for i in range(len(seq_up) - length + 1):
                tokens.add(seq_up[i:i + length])
        sorted_tokens = sorted(tokens)
        offsets[length] = (next_idx, next_idx + len(sorted_tokens))
        for token in sorted_tokens:
            vocab[token] = next_idx
            next_idx += 1

    meta = {"offsets": offsets, "max_index": next_idx - 1}
    return vocab, meta


def freeze_global_seq_vocab(
        vocab: Dict[str, int],
        meta: Dict[str, Union[int, Dict[int, Tuple[int, int]]]] = None,
        pad_index: int = 0
) -> None:
    """Freeze the global sequence vocabulary (unknown kmers map to padding)."""
    global dict_sequence, _SEQ_VOCAB_META
    dict_sequence = defaultdict(lambda: pad_index)
    dict_sequence.update(vocab)
    if meta is None:
        meta = {"max_index": max(vocab.values(), default=0), "offsets": {}}
    _SEQ_VOCAB_META = meta


def get_seq_vocab_meta() -> Dict[str, Union[int, Dict[int, Tuple[int, int]]]]:
    """Expose sequence vocab meta information (useful for setting embedding sizes)."""
    return _SEQ_VOCAB_META


def build_smiles_vocab(smiles_list: Iterable[str]) -> Dict[str, int]:
    """Build character-level SMILES vocabulary (index 0 reserved for padding)."""
    chars = set()
    for smiles in smiles_list:
        if smiles is None:
            continue
        chars.update(str(smiles))
    return {ch: idx + 1 for idx, ch in enumerate(sorted(chars))}


def freeze_global_smiles_vocab(vocab: Dict[str, int], pad_index: int = 0) -> None:
    """Freeze the global SMILES vocabulary (unknown chars map to padding)."""
    global dict_smiles, _SMILES_VOCAB_SIZE
    dict_smiles = defaultdict(lambda: pad_index)
    dict_smiles.update(vocab)
    _SMILES_VOCAB_SIZE = max(vocab.values(), default=0)


def get_smiles_vocab_size() -> int:
    """Return the maximum SMILES index available (excludes padding)."""
    return _SMILES_VOCAB_SIZE


def cache_graph() -> bool:
    return CACHE_GRAPH


def set_cache_graph(cache_graph: bool) -> None:
    global CACHE_GRAPH
    CACHE_GRAPH = cache_graph


def empty_cache():
    SMILES_TO_GRAPH.clear()
    SMILES_TO_MOL.clear()


CACHE_MOL = True
SMILES_TO_MOL: Dict[str, Union[Chem.Mol, Tuple[Chem.Mol, Chem.Mol]]] = {}


def cache_mol() -> bool:
    return CACHE_MOL


def set_cache_mol(cache_mol: bool) -> None:
    global CACHE_MOL
    CACHE_MOL = cache_mol


class MoleculeDatapoint:

    def __init__(self,
                 smiles: List[str],
                 sequences: List[str],
                 targets: List[Optional[float]] = None,
                 drug_index: int = None,
                 protein_index: int = None,
                 row: OrderedDict = None,
                 data_weight: float = 1,
                 features: np.ndarray = None,
                 features_generator: List[str] = None,
                 atom_features: np.ndarray = None,
                 atom_descriptors: np.ndarray = None,
                 bond_features: np.ndarray = None,
                 overwrite_default_atom_features: bool = False,
                 overwrite_default_bond_features: bool = False):

        self.smiles = smiles
        self.sequences = sequences
        self.targets = targets
        self.drug_index = drug_index
        self.protein_index = protein_index
        self.data_weight = data_weight
        self.features = features
        self.atom_descriptors = atom_descriptors
        self.atom_features = atom_features
        self.bond_features = bond_features
        self.overwrite_default_atom_features = overwrite_default_atom_features
        self.overwrite_default_bond_features = overwrite_default_bond_features
        self.is_reaction = is_reaction()
        self.is_explicit_h = is_explicit_h()
        self.raw_features, self.raw_targets = self.features, self.targets
        self.raw_atom_descriptors, self.raw_atom_features, self.raw_bond_features = \
            self.atom_descriptors, self.atom_features, self.bond_features

    @property
    def mol(self) -> Union[List[Chem.Mol], List[Tuple[Chem.Mol, Chem.Mol]]]:
        """Gets the corresponding list of RDKit molecules for the corresponding SMILES list."""
        mol = make_mols(self.smiles, self.is_reaction, self.is_explicit_h)

        if cache_mol():
            for s, m in zip(self.smiles, mol):
                SMILES_TO_MOL[s] = m

        return mol

    @property
    def number_of_molecules(self) -> int:
        return len(self.smiles)

    def set_drug_index(self, drug_index):
        self.drug_index = drug_index

    def set_protein_index(self, protein_index):
        self.protein_index = protein_index

    def set_features(self, features: np.ndarray) -> None:
        self.features = features

    def set_atom_descriptors(self, atom_descriptors: np.ndarray) -> None:
        self.atom_descriptors = atom_descriptors

    def set_atom_features(self, atom_features: np.ndarray) -> None:
        self.atom_features = atom_features

    def set_bond_features(self, bond_features: np.ndarray) -> None:
        self.bond_features = bond_features

    def extend_features(self, features: np.ndarray) -> None:
        self.features = np.append(self.features, features) if self.features is not None else features

    def num_tasks(self) -> int:
        return len(self.targets)

    def set_targets(self, targets: List[Optional[float]]):
        self.targets = targets

    def add_features(self) -> List[np.ndarray]:
        if len(self._data) == 0 or self._data[0].features is None:
            return None
        a = []
        for d in self._data:
            features_vec = AllChem.GetMorganFingerprintAsBitVect(d.mol[0], radius=2, nBits=2048)
            features = np.zeros((1,))
            DataStructs.ConvertToNumpyArray(features_vec, features)
            a.append(features)
        return a

    def reset_features_and_targets(self) -> None:
        self.features, self.targets = self.raw_features, self.raw_targets
        self.atom_descriptors, self.atom_features, self.bond_features = \
            self.raw_atom_descriptors, self.raw_atom_features, self.raw_bond_features


class MoleculeDataset(Dataset):
    def __init__(self, data: List[MoleculeDatapoint]):
        self._data = data
        self._scaler = None
        self._batch_graph = None
        self._random = Random()

    def get_drug_index(self):
        map_index = [d.drug_index for d in self._data]
        return torch.LongTensor(map_index)

    def get_protein_index(self):
        map_index = [d.protein_index for d in self._data]
        return torch.LongTensor(map_index)

    def get_pockets(self):
        return [d.pockets for d in self._data]

    def smiles(self, flatten: bool = False) -> Union[List[str], List[List[str]]]:
        if flatten:
            return [print(smiles) for d in self._data for smiles in d.smiles]
        smiles_list = []
        for d in self._data:
            smiles_char = self.embedding_smiles(d.smiles[0])
            if len(smiles_char) > smiles_len:
                smiles = torch.LongTensor(smiles_char[:smiles_len])
                smiles_list.append(smiles)
            else:
                smiles = torch.LongTensor(smiles_char + [0]*(smiles_len-len(smiles_char)))
                smiles_list.append(smiles)
        smiles_tensor = torch.stack(smiles_list)
        return smiles_tensor

    def embedding_smiles(self, smiles:str):
        smiles_embedding = []
        for char in str(smiles or ""):
            smiles_embedding.append(dict_smiles[char])
        return smiles_embedding

    def smiles_save(self, flatten: bool = False) -> Union[List[str], List[List[str]]]:
        if flatten:
            return [print(smiles) for d in self._data for smiles in d.smiles]
        return [d.smiles for d in self._data]

    def sequences(self, flatten: bool = False) -> Union[List[str], List[List[str]]]:
        if flatten:
            return [sequences for d in self._data for sequences in d.sequences]
        return [d.sequences for d in self._data]

    def generate_two_mer(self, sequence: str):
        seq = str(sequence or "").upper()
        coding = []
        for i in range(max(len(seq) - 1, 0)):
            coding.append(dict_sequence[seq[i:i + 2]])
        if len(coding) > sequence_len:
            coding = coding[:sequence_len]
        else:
            coding += [0]*(sequence_len-len(coding))
        tensor = torch.LongTensor(coding)
        return tensor

    def generate_one_mer(self, sequence: str):
        seq = str(sequence or "").upper()
        coding = []
        for i in range(max(len(seq) - 1, 0)):
            coding.append(dict_sequence[seq[i:i + 1]])
        if len(coding) > sequence_len:
            coding = coding[:sequence_len]
        else:
            coding += [0]*(sequence_len-len(coding))
        tensor = torch.LongTensor(coding)
        return tensor

    def generate_three_mer(self, sequence: str):
        seq = str(sequence or "").upper()
        coding = []
        for i in range(max(len(seq) - 1, 0)):
            coding.append(dict_sequence[seq[i:i + 3]])
        if len(coding) > sequence_len:
            coding = coding[:sequence_len]
        else:
            coding += [0]*(sequence_len-len(coding))
        tensor = torch.LongTensor(coding)
        return tensor

    def three_mer(self):
        kmer_list = []
        for d in self._data:
            kmer_list.append(self.generate_three_mer(d.sequences[0]))
        kmer_tensor = torch.stack(kmer_list)
        return kmer_tensor

    def one_mer(self) -> Union[List[str], List[List[str]]]:
        kmer_list = []
        for d in self._data:
            kmer_list.append(self.generate_two_mer(d.sequences[0]))
        kmer_tensor = torch.stack(kmer_list)
        return kmer_tensor

    def two_mer(self) -> Union[List[str], List[List[str]]]:
        kmer_list = []
        for d in self._data:
            kmer_list.append(self.generate_two_mer(d.sequences[0]))
        kmer_tensor = torch.stack(kmer_list)
        return kmer_tensor

    def mols(self, flatten: bool = False) -> Union[
        List[Chem.Mol], List[List[Chem.Mol]], List[Tuple[Chem.Mol, Chem.Mol]], List[List[Tuple[Chem.Mol, Chem.Mol]]]]:
        if flatten:
            return [mol for d in self._data for mol in d.mol]
        return [d.mol for d in self._data]

    def add_features(self) -> List[np.ndarray]:
        list_fingvecs = []
        for d in self._data:
            from rdkit import Chem, DataStructs
            features_vec = AllChem.GetMorganFingerprintAsBitVect(d.mol[0], radius=2, nBits=2048)
            features = np.zeros((1,))
            DataStructs.ConvertToNumpyArray(features_vec, features)
            list_fingvecs.append(features)
        return list_fingvecs

    @property
    def number_of_molecules(self) -> int:
        return self._data[0].number_of_molecules if len(self._data) > 0 else None

    def batch_graph(self) -> List[BatchMolGraph]:
        if self._batch_graph is None:
            self._batch_graph = []
            mol_graphs = []
            for d in self._data:
                mol_graphs_list = []
                for s, m in zip(d.smiles, d.mol):
                    if s in SMILES_TO_GRAPH:
                        mol_graph = SMILES_TO_GRAPH[s]
                    else:
                        if len(d.smiles) > 1 and (d.atom_features is not None or d.bond_features is not None):
                            raise NotImplementedError('Atom descriptors are currently only supported with one molecule '
                                                      'per input (i.e., number_of_molecules = 1).')
                        mol_graph = MolGraph(m, d.atom_features, d.bond_features,
                                             overwrite_default_atom_features=d.overwrite_default_atom_features,
                                             overwrite_default_bond_features=d.overwrite_default_bond_features)
                        if cache_graph():
                            SMILES_TO_GRAPH[s] = mol_graph
                    mol_graphs_list.append(mol_graph)
                mol_graphs.append(mol_graphs_list)
            self._batch_graph = [BatchMolGraph([g[i] for g in mol_graphs]) for i in range(len(mol_graphs[0]))]
        return self._batch_graph

    def features(self) -> List[np.ndarray]:
        if len(self._data) == 0 or self._data[0].features is None:
            return None
        return [d.features for d in self._data]

    def atom_features(self) -> List[np.ndarray]:
        if len(self._data) == 0 or self._data[0].atom_features is None:
            return None
        return [d.atom_features for d in self._data]

    def atom_descriptors(self) -> List[np.ndarray]:
        if len(self._data) == 0 or self._data[0].atom_descriptors is None:
            return None
        return [d.atom_descriptors for d in self._data]

    def bond_features(self) -> List[np.ndarray]:
        if len(self._data) == 0 or self._data[0].bond_features is None:
            return None
        return [d.bond_features for d in self._data]

    def data_weights(self) -> List[float]:
        return [d.data_weight for d in self._data]
    def targets(self) -> List[List[Optional[float]]]:
        return [d.targets for d in self._data]

    def num_tasks(self) -> int:
        return self._data[0].num_tasks() if len(self._data) > 0 else None

    def features_size(self) -> int:
        return len(self._data[0].features) if len(self._data) > 0 and self._data[0].features is not None else None

    def atom_descriptors_size(self) -> int:
        return len(self._data[0].atom_descriptors[0]) \
            if len(self._data) > 0 and self._data[0].atom_descriptors is not None else None

    def atom_features_size(self) -> int:
        return len(self._data[0].atom_features[0]) \
            if len(self._data) > 0 and self._data[0].atom_features is not None else None

    def bond_features_size(self) -> int:
        return len(self._data[0].bond_features[0]) \
            if len(self._data) > 0 and self._data[0].bond_features is not None else None

    def normalize_features(self, scaler: StandardScaler = None, replace_nan_token: int = 0,
                           scale_atom_descriptors: bool = False, scale_bond_features: bool = False) -> StandardScaler:
        if len(self._data) == 0 or \
                (self._data[0].features is None and not scale_bond_features and not scale_atom_descriptors):
            return None

        if scaler is not None:
            self._scaler = scaler

        elif self._scaler is None:
            if scale_atom_descriptors and not self._data[0].atom_descriptors is None:
                features = np.vstack([d.raw_atom_descriptors for d in self._data])
            elif scale_atom_descriptors and not self._data[0].atom_features is None:
                features = np.vstack([d.raw_atom_features for d in self._data])
            elif scale_bond_features:
                features = np.vstack([d.raw_bond_features for d in self._data])
            else:
                features = np.vstack([d.raw_features for d in self._data])
            self._scaler = StandardScaler(replace_nan_token=replace_nan_token)
            self._scaler.fit(features)

        if scale_atom_descriptors and not self._data[0].atom_descriptors is None:
            for d in self._data:
                d.set_atom_descriptors(self._scaler.transform(d.raw_atom_descriptors))
        elif scale_atom_descriptors and not self._data[0].atom_features is None:
            for d in self._data:
                d.set_atom_features(self._scaler.transform(d.raw_atom_features))
        elif scale_bond_features:
            for d in self._data:
                d.set_bond_features(self._scaler.transform(d.raw_bond_features))
        else:
            for d in self._data:
                d.set_features(self._scaler.transform(d.raw_features.reshape(1, -1))[0])

        return self._scaler

    def normalize_targets(self) -> StandardScaler:
        targets = [d.raw_targets for d in self._data]
        scaler = StandardScaler().fit(targets)
        scaled_targets = scaler.transform(targets).tolist()
        self.set_targets(scaled_targets)

        return scaler

    def set_targets(self, targets: List[List[Optional[float]]]) -> None:
        assert len(self._data) == len(targets)
        for i in range(len(self._data)):
            self._data[i].set_targets(targets[i])

    def reset_features_and_targets(self) -> None:
        for d in self._data:
            d.reset_features_and_targets()

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, item) -> Union[MoleculeDatapoint, List[MoleculeDatapoint]]:
        return self._data[item]


class MoleculeSampler(Sampler):
    def __init__(self,
                 dataset: MoleculeDataset,
                 class_balance: bool = False,
                 shuffle: bool = False,
                 seed: int = 0):
        super(Sampler, self).__init__()

        self.dataset = dataset
        self.class_balance = class_balance
        self.shuffle = shuffle
        self._random = Random(seed)

        if self.class_balance:
            indices = np.arange(len(dataset))
            has_active = np.array([any(target == 1 for target in datapoint.targets) for datapoint in dataset])
            self.positive_indices = indices[has_active].tolist()
            self.negative_indices = indices[~has_active].tolist()
            self.length = 2 * min(len(self.positive_indices), len(self.negative_indices))
        else:
            self.positive_indices = self.negative_indices = None

            self.length = len(self.dataset)

    def __iter__(self) -> Iterator[int]:
        if self.class_balance:
            if self.shuffle:
                self._random.shuffle(self.positive_indices)
                self._random.shuffle(self.negative_indices)
            indices = [index for pair in zip(self.positive_indices, self.negative_indices) for index in pair]
        else:
            indices = list(range(len(self.dataset)))
            if self.shuffle:
                self._random.shuffle(indices)
        return iter(indices)

    def __len__(self) -> int:
        return self.length


def construct_molecule_batch(data: List[MoleculeDatapoint]) -> MoleculeDataset:
    data = MoleculeDataset(data)
    data.batch_graph()
    return data


class MoleculeDataLoader(DataLoader):
    def __init__(self,
                 dataset: MoleculeDataset,
                 batch_size: int = 50,
                 num_workers: int = 8,
                 class_balance: bool = False,
                 shuffle: bool = False,
                 seed: int = 0):
        self._dataset = dataset
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._class_balance = class_balance
        self._shuffle = shuffle
        self._seed = seed
        self._context = None
        self._timeout = 0
        is_main_thread = threading.current_thread() is threading.main_thread()
        if not is_main_thread and self._num_workers > 0:
            self._context = 'forkserver'
            self._timeout = 3600

        self._sampler = MoleculeSampler(
            dataset=self._dataset,
            class_balance=self._class_balance,
            shuffle=self._shuffle,
            seed=self._seed
        )

        super(MoleculeDataLoader, self).__init__(
            dataset=self._dataset,
            batch_size=self._batch_size,
            sampler=self._sampler,
            num_workers=self._num_workers,
            collate_fn=construct_molecule_batch,
            multiprocessing_context=self._context,
            timeout=self._timeout
        )

    @property
    def targets(self) -> List[List[Optional[float]]]:
        if self._class_balance or self._shuffle:
            raise ValueError('Cannot safely extract targets when class balance or shuffle are enabled.')
        return [self._dataset[index].targets for index in self._sampler]

    @property
    def iter_size(self) -> int:
        return len(self._sampler)

    def __iter__(self) -> Iterator[MoleculeDataset]:
        return super(MoleculeDataLoader, self).__iter__()


def make_mols(smiles: List[str], reaction: bool, keep_h: bool):
    if reaction:
        mol = [SMILES_TO_MOL[s] if s in SMILES_TO_MOL else (
        make_mol(s.split(">")[0], keep_h), make_mol(s.split(">")[-1], keep_h)) for s in smiles]
    else:
        mol = [SMILES_TO_MOL[s] if s in SMILES_TO_MOL else make_mol(s, keep_h) for s in smiles]
    return mol

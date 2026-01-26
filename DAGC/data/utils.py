import pickle
import random
from collections import OrderedDict
import csv
from logging import Logger
from random import Random
from typing import List, Optional, Set, Tuple, Union
import os
from rdkit import Chem
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from .data import MoleculeDatapoint, MoleculeDataset
from DAGC.args import PredictArgs, TrainArgs
from DAGC.features import load_features, load_valid_atom_or_bond_features
from DAGC.data.data import (
    build_kmer_vocab,
    build_smiles_vocab,
    freeze_global_seq_vocab,
    freeze_global_smiles_vocab,
    get_seq_vocab_meta,
    get_smiles_vocab_size,
)


def preprocess_smiles_columns(path: str,
                              smiles_columns: Optional[Union[str, List[Optional[str]]]],
                              number_of_molecules: int = 1) -> List[Optional[str]]:
    if smiles_columns is None:
        if os.path.isfile(path):
            columns = get_header(path)
            smiles_columns = columns[:number_of_molecules]
        else:
            smiles_columns = [None] * number_of_molecules
    else:
        if not isinstance(smiles_columns, list):
            smiles_columns = [smiles_columns]
        if os.path.isfile(path):
            columns = get_header(path)
            if len(smiles_columns) != number_of_molecules:
                raise ValueError('Length of smiles_columns must match number_of_molecules.')
            if any([smiles not in columns for smiles in smiles_columns]):
                raise ValueError('Provided smiles_columns do not match the header of data file.')
    return smiles_columns


def get_task_names(path: str,
                   smiles_columns: Union[str, List[str]] = None,
                   target_columns: List[str] = None,
                   ignore_columns: List[str] = None) -> List[str]:
    if target_columns is not None:
        return target_columns

    columns = get_header(path)

    if not isinstance(smiles_columns, list):
        smiles_columns = preprocess_smiles_columns(path=path, smiles_columns=smiles_columns)

    ignore_columns = set(smiles_columns + ([] if ignore_columns is None else ignore_columns))

    target_names = [column for column in columns if column not in ignore_columns]

    return target_names


def get_header(path: str) -> List[str]:
    with open(path) as f:
        header = next(csv.reader(f))
    return header


def get_data_weights(path: str) -> List[float]:
    weights = []
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for line in reader:
            weights.append(float(line[0]))
    avg_weight = sum(weights) / len(weights)
    weights = [w / avg_weight for w in weights]
    if min(weights) < 0:
        raise ValueError('Data weights must be non-negative for each datapoint.')
    return weights


def get_smiles(path: str,
               smiles_columns: Union[str, List[str]] = None,
               header: bool = True,
               flatten: bool = False
               ) -> Union[List[str], List[List[str]]]:
    if smiles_columns is not None and not header:
        raise ValueError('If smiles_column is provided, the CSV file must have a header.')

    if not isinstance(smiles_columns, list):
        smiles_columns = preprocess_smiles_columns(path=path, smiles_columns=smiles_columns)

    with open(path) as f:
        if header:
            reader = csv.DictReader(f)
        else:
            reader = csv.reader(f)
            smiles_columns = 0

        smiles = [[row[c] for c in smiles_columns] for row in reader]

    if flatten:
        smiles = [smile for smiles_list in smiles for smile in smiles_list]

    return smiles


def filter_invalid_smiles(data: MoleculeDataset) -> MoleculeDataset:
    return MoleculeDataset([datapoint for datapoint in tqdm(data)
                            if all(s != '' for s in datapoint.smiles) and all(m is not None for m in datapoint.mol)
                            and all(m.GetNumHeavyAtoms() > 0 for m in datapoint.mol if not isinstance(m, tuple))
                            and all(
            m[0].GetNumHeavyAtoms() + m[1].GetNumHeavyAtoms() > 0 for m in datapoint.mol if isinstance(m, tuple))])


def get_data(path: str,
             smiles_columns: Union[str, List[str]] = None,
             target_columns: List[str] = None,
             ignore_columns: List[str] = None,
             skip_invalid_smiles: bool = True,
             args: Union[TrainArgs, PredictArgs] = None,
             data_weights_path: str = None,
             features_path: List[str] = None,
             features_generator: List[str] = None,
             atom_descriptors_path: str = None,
             bond_features_path: str = None,
             max_data_size: int = None,
             store_row: bool = False,
             logger: Logger = None,
             skip_none_targets: bool = False) -> MoleculeDataset:
    debug = logger.debug if logger is not None else print
    if args is not None:
        smiles_columns = smiles_columns if smiles_columns is not None else args.smiles_columns
        target_columns = target_columns if target_columns is not None else args.target_columns
        ignore_columns = ignore_columns if ignore_columns is not None else args.ignore_columns
        data_weights_path = data_weights_path if data_weights_path is not None else args.data_weights_path
        features_path = features_path if features_path is not None else args.features_path
        features_generator = features_generator if features_generator is not None else args.features_generator
        atom_descriptors_path = atom_descriptors_path if atom_descriptors_path is not None \
            else args.atom_descriptors_path
        bond_features_path = bond_features_path if bond_features_path is not None \
            else args.bond_features_path
        max_data_size = max_data_size if max_data_size is not None else args.max_data_size

    if not isinstance(smiles_columns, list):
        smiles_columns = preprocess_smiles_columns(path=path, smiles_columns=smiles_columns)

    max_data_size = max_data_size or float('inf')

    if features_path is not None:
        features_data = []
        for feat_path in features_path:
            features_data.append(load_features(feat_path))  # each is num_data x num_features
        features_data = np.concatenate(features_data, axis=1)
    else:
        features_data = None

    if data_weights_path is not None:
        data_weights = get_data_weights(data_weights_path)
    else:
        data_weights = None

    with open(path) as f:
        reader = csv.DictReader(f)
        print('--------------------------------------------------------')
        if target_columns is None:
            target_columns = get_task_names(
                path=path,
                smiles_columns=smiles_columns,
                target_columns=target_columns,
                ignore_columns=ignore_columns,
            )
        dataset_path = os.path.dirname(os.path.abspath(path))
        with open(os.path.join(dataset_path, 'smiles_to_index.pkl'), 'rb') as f_d:
            drug_dict = pickle.load(f_d)
        with open(os.path.join(dataset_path, 'sequence_to_index.pkl'), 'rb') as f_p:
            protein_dict = pickle.load(f_p)

        all_smiles, all_proteins, all_targets = [], [], []
        all_drug_index, all_protein_index = [], []
        all_features, all_weights = [], []
        all_rows = [] if store_row else None
        seq_strings, smiles_strings = [], []

        max_items = None if max_data_size == float('inf') else int(max_data_size)

        for idx, row in enumerate(tqdm(reader)):
            smiles = [row[c].strip() for c in smiles_columns]
            protein_seq = str(row.get('sequence', '')).strip().upper()
            proteins = [protein_seq]

            targets = [float(row[column]) if row[column] != '' else None for column in target_columns]
            if skip_none_targets and all(x is None for x in targets):
                continue

            smiles_strings.extend(smiles)
            seq_strings.append(protein_seq)

            all_smiles.append(smiles)
            all_targets.append(targets)
            all_proteins.append(proteins)

            if smiles[0] not in drug_dict:
                print(f"[WARN] 未注册 SMILES: {smiles[0][:30]}... 自动分配索引 {len(drug_dict)}")
                drug_dict[smiles[0]] = len(drug_dict)
            all_drug_index.append(int(drug_dict[smiles[0]]))

            if protein_seq not in protein_dict:
                print(f"[WARN] 未注册蛋白序列 {protein_seq[:30]}... 自动分配索引 {len(protein_dict)}")
                protein_dict[protein_seq] = len(protein_dict)
            all_protein_index.append(int(protein_dict[protein_seq]))

            if features_data is not None:
                if idx >= len(features_data):
                    raise IndexError("features_data 与数据行数不匹配，请检查输入特征文件。")
                all_features.append(features_data[idx])

            if data_weights is not None:
                if idx >= len(data_weights):
                    raise IndexError("data_weights 与数据行数不匹配，请检查权重文件。")
                all_weights.append(data_weights[idx])

            if store_row:
                all_rows.append(row)

            if max_items is not None and len(all_smiles) >= max_items:
                break

    seq_vocab, seq_meta = build_kmer_vocab(seq_strings, k=(1, 2, 3))
    freeze_global_seq_vocab(seq_vocab, seq_meta)

    smiles_vocab = build_smiles_vocab(smiles_strings)
    freeze_global_smiles_vocab(smiles_vocab)

    if args is not None:
        seq_max_index = seq_meta.get("max_index", 0) + 1
        args.seq_vocab_size = max(getattr(args, "seq_vocab_size", 0), seq_max_index)
        args.vocab_size = max(args.vocab_size, seq_max_index)
        offsets = seq_meta.get("offsets", {})
        args.one_mer_classes = max(args.one_mer_classes, offsets.get(1, (0, 0))[1])
        args.two_mer_classes = max(args.two_mer_classes, offsets.get(2, (0, 0))[1])
        args.three_mer_classes = max(args.three_mer_classes, offsets.get(3, (0, 0))[1])
        args.smiles_element_classes = max(args.smiles_element_classes, get_smiles_vocab_size() + 1)

        atom_features = None
        atom_descriptors = None
        if args is not None and args.atom_descriptors is not None:
            try:
                descriptors = load_valid_atom_or_bond_features(atom_descriptors_path, [x[0] for x in all_smiles])
            except Exception as e:
                raise ValueError(f'Failed to load or validate custom atomic descriptors or features: {e}')

            if args.atom_descriptors == 'feature':
                atom_features = descriptors
            elif args.atom_descriptors == 'descriptor':
                atom_descriptors = descriptors

        bond_features = None
        if args is not None and args.bond_features_path is not None:
            try:
                bond_features = load_valid_atom_or_bond_features(bond_features_path, [x[0] for x in all_smiles])
            except Exception as e:
                raise ValueError(f'Failed to load or validate custom bond features: {e}')

        data = MoleculeDataset([
            MoleculeDatapoint(
                smiles=smiles,
                sequences=sequences,
                targets=targets,
                drug_index=drug_index,
                protein_index=protein_index,
                row=all_rows[i] if store_row else None,
                data_weight=all_weights[i] if data_weights is not None else 1.,
                features_generator=features_generator,
                features=all_features[i] if features_data is not None else None,
                atom_features=atom_features[i] if atom_features is not None else None,
                atom_descriptors=atom_descriptors[i] if atom_descriptors is not None else None,
                bond_features=bond_features[i] if bond_features is not None else None,
                overwrite_default_atom_features=args.overwrite_default_atom_features if args is not None else False,
                overwrite_default_bond_features=args.overwrite_default_bond_features if args is not None else False
            ) for i, (smiles, sequences, targets, drug_index, protein_index) in
            tqdm(enumerate(zip(all_smiles, all_proteins, all_targets, all_drug_index, all_protein_index)), total=len(all_smiles))
        ])

    if skip_invalid_smiles:
        original_data_len = len(data)
        data = filter_invalid_smiles(data)

        if len(data) < original_data_len:
            debug(f'Warning: {original_data_len - len(data)} SMILES are invalid.')

    return data


def get_data_from_smiles(smiles: List[List[str]],
                         skip_invalid_smiles: bool = True,
                         logger: Logger = None,
                         features_generator: List[str] = None) -> MoleculeDataset:
    debug = logger.debug if logger is not None else print

    data = MoleculeDataset([
        MoleculeDatapoint(
            smiles=smile,
            row=OrderedDict({'smiles': smile}),
            features_generator=features_generator
        ) for smile in smiles
    ])

    if skip_invalid_smiles:
        original_data_len = len(data)
        data = filter_invalid_smiles(data)

        if len(data) < original_data_len:
            debug(f'Warning: {original_data_len - len(data)} SMILES are invalid.')

    return data


def split_data(data: MoleculeDataset,
               fold: int,
               split_type: str = 'random',
               sizes: Tuple[float, float, float] = (0.7, 0.2, 0.1),
               seed: int = 0,
               num_folds: int = 10,
               args: TrainArgs = None,
               logger: Logger = None):
    random = Random(seed)

    if args is not None:
        folds_file, val_fold_index, test_fold_index = \
            args.folds_file, args.val_fold_index, args.test_fold_index
    else:
        folds_file = val_fold_index = test_fold_index = None

    if split_type == 'random':
        indices = list(range(len(data)))
        train = []
        val = []
        train_val_size = int((sizes[0] + sizes[1]) * len(data))
        test = [data[i] for i in indices[train_val_size:]]
        val_size = int((sizes[1]) * len(data))
        for i in indices[:train_val_size]:
            if i not in indices[val_size * fold:val_size * (fold + 1)]:
                train.append(data[i])
            else:
                val.append(data[i])
        return MoleculeDataset(train), MoleculeDataset(val), MoleculeDataset(test)
    elif split_type == 'stratified':
        # Currently only support binary classification (single task)
        targets = data.targets()
        labels = []
        valid_indices = []
        for idx, t in enumerate(targets):
            if len(t) == 0 or t[0] is None:
                continue
            labels.append(int(t[0]))
            valid_indices.append(idx)

        if len(set(labels)) < 2:
            raise ValueError("Stratified split requires at least two classes.")

        labels = np.array(labels)
        valid_indices = np.array(valid_indices)

        # First split out test set
        sss = StratifiedShuffleSplit(n_splits=1, test_size=sizes[2], random_state=seed)
        train_val_idx_rel, test_idx_rel = next(sss.split(valid_indices, labels))
        test_indices = valid_indices[test_idx_rel].tolist()
        train_val_indices = valid_indices[train_val_idx_rel]
        train_val_labels = labels[train_val_idx_rel]

        skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        fold_count = 0
        train_indices = val_indices = None
        for train_rel, val_rel in skf.split(train_val_indices, train_val_labels):
            if fold_count == fold:
                train_indices = train_val_indices[train_rel].tolist()
                val_indices = train_val_indices[val_rel].tolist()
                break
            fold_count += 1
        if train_indices is None or val_indices is None:
            raise ValueError(f"Fold index {fold} out of range for stratified split.")

        train_data = [data[i] for i in train_indices]
        val_data = [data[i] for i in val_indices]
        test_data = [data[i] for i in test_indices]

        return MoleculeDataset(train_data), MoleculeDataset(val_data), MoleculeDataset(test_data)

    else:
        raise ValueError(f'split_type "{split_type}" not supported.')


def get_class_sizes(data: MoleculeDataset) -> List[List[float]]:
    targets = data.targets()
    valid_targets = [[] for _ in range(data.num_tasks())]
    for i in range(len(targets)):
        for task_num in range(len(targets[i])):
            if targets[i][task_num] is not None:
                valid_targets[task_num].append(targets[i][task_num])

    class_sizes = []
    for task_targets in valid_targets:
        if set(np.unique(task_targets)) > {0, 1}:
            raise ValueError('Classification dataset must only contains 0s and 1s.')

        try:
            ones = np.count_nonzero(task_targets) / len(task_targets)
        except ZeroDivisionError:
            ones = float('nan')
            print('Warning: class has no targets')
        class_sizes.append([1 - ones, ones])

    return class_sizes


#  TODO: Validate multiclass dataset type.
def validate_dataset_type(data: MoleculeDataset, dataset_type: str) -> None:
    target_set = {target for targets in data.targets() for target in targets} - {None}
    classification_target_set = {0, 1}

    if dataset_type == 'classification' and not (target_set <= classification_target_set):
        raise ValueError('Classification data targets must only be 0 or 1 (or None). '
                         'Please switch to regression.')
    elif dataset_type == 'regression' and target_set <= classification_target_set:
        raise ValueError('Regression data targets must be more than just 0 or 1 (or None). '
                         'Please switch to classification.')


def validate_data(data_path: str) -> Set[str]:
    errors = set()
    header = get_header(data_path)

    with open(data_path) as f:
        reader = csv.reader(f)
        next(reader)

        smiles, targets = [], []
        for line in reader:
            smiles.append(line[0])
            targets.append(line[1:])

    if len(header) == 0:
        errors.add('Empty header')
    elif len(header) < 2:
        errors.add('Header must include task names.')

    mol = Chem.MolFromSmiles(header[0])
    if mol is not None:
        errors.add('First row is a SMILES string instead of a header.')

    for smile in tqdm(smiles, total=len(smiles)):
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            errors.add('Data includes an invalid SMILES.')

    num_tasks_set = set(len(mol_targets) for mol_targets in targets)
    if len(num_tasks_set) != 1:
        errors.add('Inconsistent number of tasks for each molecule.')

    if len(num_tasks_set) == 1:
        num_tasks = num_tasks_set.pop()
        if num_tasks != len(header) - 1:
            errors.add('Number of tasks for each molecule doesn\'t match number of tasks in header.')

    unique_targets = set(np.unique([target for mol_targets in targets for target in mol_targets]))

    if unique_targets <= {''}:
        errors.add('All targets are missing.')

    for target in unique_targets - {''}:
        try:
            float(target)
        except ValueError:
            errors.add('Found a target which is not a number.')

    return errors

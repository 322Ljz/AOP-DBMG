"""Final fixed amino-acid templates, atom features and identity masks."""
from typing import Dict, List
from functools import lru_cache
import numpy as np
from rdkit import Chem

AA_SMILES: Dict[str, str] = {'a': 'C[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'c': '[NH2:1][C@@H](CS)[C:1](=[O:1])[OH:1]', 'd': '[NH2:1][C@@H](CC(=O)O)[C:1](=[O:1])[OH:1]', 'e': '[NH2:1][C@@H](CCC(=O)O)[C:1](=[O:1])[OH:1]', 'f': '[NH2:1][C@@H](Cc1ccccc1)[C:1](=[O:1])[OH:1]', 'g': '[NH2:1]C[C:1](=[O:1])[OH:1]', 'h': '[NH2:1][C@@H](Cc1c[nH]cn1)[C:1](=[O:1])[OH:1]', 'i': 'CC[C@H](C)[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'k': 'NCCCC[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'l': 'CC(C)C[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'm': 'CSCC[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'n': 'NC(=O)C[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'p': '[O:1]=[C:1]([OH:1])[C@@H]1CCC[NH:1]1', 'q': 'NC(=O)CC[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'r': 'N=C(N)NCCC[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 's': '[NH2:1][C@@H](CO)[C:1](=[O:1])[OH:1]', 't': 'C[C@@H](O)[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'v': 'CC(C)[C@H]([NH2:1])[C:1](=[O:1])[OH:1]', 'w': '[NH2:1][C@@H](Cc1c[nH]c2ccccc12)[C:1](=[O:1])[OH:1]', 'y': '[NH2:1][C@@H](Cc1ccc(O)cc1)[C:1](=[O:1])[OH:1]'}

PRE_KNOWN_CHARGES: Dict[str, List[float]] = {
    'a': np.asarray([-0.039123207330703735, 0.10026953369379044, -0.31867286562919617, 0.3196779489517212, -0.25061309337615967, -0.48009422421455383], dtype=np.float32),
    'c': np.asarray([-0.31775620579719543, 0.11200015991926193, 0.016262903809547424, -0.17711901664733887, 0.32082220911979675, -0.25056391954421997, -0.48006388545036316], dtype=np.float32),
    'd': [-0.3179514782844312, 0.11365865612305733, 0.07124126078545635, 0.3050346970938921, -0.2523968033036173, -0.48117538323698905, 0.32057810707028217, -0.25058130351573815, -0.4800745857172687],
    'e': [-0.3184276525520085, 0.10368324144471773, -0.016649349421885624, 0.04737206978965065, 0.30291723427615275, -0.25248442381067765, -0.48122949062943815, 0.3199840300766228, -0.2506002043614457, -0.4800862798789258],
    'f': [-0.31816209755519703, 0.10718797936647743, -0.0017896024515534755, -0.045878604848919036, -0.058969174493864206, -0.06199304993033751, -0.06224871979673649, -0.06199304993033751, -0.058969174493864206, 0.32031550163956013, -0.2505863103374723, -0.48007770020344237],
    'g': [-0.3210038879654852, 0.09181423963249404, 0.31675597840558584, -0.25094762709006846, -0.4802971300243957],
    'h': [-0.31811218613827036, 0.10876025651267705, 0.017178897164274905, 0.06024039341891509, 0.023612279812735563, -0.3509036327424374, 0.09225657812635618, -0.2419485042117133, 0.3203777319132172, -0.25058513638855856, -0.4800769699266],
    'i': [-0.06505434279262352, -0.05151610953284392, -0.01848141138509252, -0.060455687487424026, 0.1056921548136058, -0.31821728010260475, 0.3202466808084985, -0.25058798571573865, -0.480078739285162],
    'k': [-0.33047349405550447, -0.00772631730786707, -0.04081917123595882, -0.05005067194555176, -0.027103291386504948, 0.10312285864403094, -0.3184410722479449, 0.3199673002470266, -0.2506004737905258, -0.480086447570925],
    'l': [-0.06269972167121216, -0.045080166422972974, -0.06269972167121216, -0.02482571487726739, 0.10336652779889306, -0.318432533704274, 0.319977946620586, -0.25060026439075556, -0.48008631732626356],
    'm': [-0.0183989130276329, -0.1653569719042017, -0.00497659329816642, -0.018028983910199952, 0.10391068699378787, -0.31841548940258046, 0.31999919762538026, -0.25059986574145887, -0.4800860693347356],
    'n': [-0.3696138646860766, 0.21908715699891673, -0.27528806213181317, 0.052212076976201664, 0.11193696290241258, -0.3180077842981259, 0.3205079032307336, -0.2505826441604921, -0.48007541965947526],
    'p': [-0.2505912754138858, 0.32019187971860097, -0.4800807667669501, 0.1056602413452867, -0.025726752171922784, -0.03858365637242377, -0.0040133371139500825, -0.3044126047469949],
    'q': [-0.36967889475861154, 0.21698956994421906, -0.2753727891086628, 0.02829717464997152, -0.018362474406193877, 0.10361820954695432, -0.3184286038019241, 0.3199828445702351, -0.2506002149123391, -0.4800862864649938],
    'r': [-0.2696220712335562, 0.1852050281452333, -0.3701604379911457, -0.35676207127350623, 0.017531796964524702, -0.03363639331536647, -0.02547686392736632, 0.10318774485000681, -0.3184401009190972, 0.31996851078193783, -0.25060046290166194, -0.48008644077399965],
    's': [-0.31651542552659373, 0.12646568376767636, 0.0690228079113918, -0.39413557675578653, 0.3223711468486876, -0.25049509689415916, -0.4800213961433728],
    't': [-0.03681053784794758, 0.07704548439014013, -0.39117403578585813, 0.12904528397618095, -0.3162811118763512, 0.32266366773949673, -0.25048182094826726, -0.4800132023099517],
    'v': [-0.060711309783474096, -0.021064293477971893, -0.060711309783474096, 0.10543802912336016, -0.3182259539493781, 0.3202358658393586, -0.2505881962217371, -0.48007887022192064],
    'w': [-0.31816095861050087, 0.10726664689345959, 0.00032329871948459876, -0.020502848541995324, 0.004974458898798647, -0.36088879768036697, 0.045629818510211806, -0.03800302192645751, -0.06015891166800087, -0.061509233239626836, -0.05256269151952807, 0.0026344222033379563, 0.32031692105916915, -0.2505862977713386, -0.4800776923593587],
    'y': [-0.31816209743565643, 0.10718801610357671, -0.0017850394584956058, -0.045610041081834043, -0.0552944273388702, -0.019954155177891012, 0.11509485950992565, -0.5079666451758841, -0.019954155177891012, -0.0552944273388702, 0.32031550178849594, -0.2505863103371687, -0.48007770020325236],
}

GRAPH_MAX_ATOMS = 15
GRAPH_FEATURE_DIM = 21

def one_of_k_encoding_unk(x, allowable_set):
    """One-hot encode a value, mapping unknown values to the final bucket."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == item for item in allowable_set]

def get_ring_info(atom) -> List[int]:
    """Return simple ring membership features."""
    return [1 if atom.IsInRingSize(size) else 0 for size in range(5, 7)]

def atom_feature(atom) -> np.ndarray:
    """Build non-charge atom descriptors before appending the partial-charge channel."""
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(), ["C", "N", "O", "S"])
        + one_of_k_encoding_unk(atom.GetDegree(), [1, 2, 3])
        + one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3])
        + one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3])
        + [atom.GetIsAromatic()]
        + get_ring_info(atom)
        + [int(atom.GetHybridization()) + 1],
        dtype=np.float32,
    )

def normalize_adjacency(adjacency: np.ndarray) -> np.ndarray:
    """Symmetrically normalize an adjacency matrix with self-loops."""
    adj_hat = adjacency + np.eye(adjacency.shape[0])
    degree = np.asarray(adj_hat.sum(1), dtype=np.float32)
    degree = np.power(degree, -0.5)
    degree[np.isinf(degree)] = 0.0
    degree_matrix = np.diag(degree)
    return adj_hat.dot(degree_matrix).transpose().dot(degree_matrix)

def normalize_features(features: np.ndarray) -> np.ndarray:
    """Normalize atom features row-wise."""
    denom = features.sum(1).reshape(-1, 1)
    denom[denom == 0.0] = 1.0
    return features / denom

def residue_to_gcn_inputs(residue: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert one amino acid residue to padded atom features and padded normalized adjacency.

    Returns
    -------
    atom_features:
        np.ndarray with shape (GRAPH_MAX_ATOMS, GRAPH_FEATURE_DIM)
    adjacency:
        np.ndarray with shape (GRAPH_MAX_ATOMS, GRAPH_MAX_ATOMS)
    """
    residue_key = residue.lower()
    if residue_key not in AA_SMILES:
        raise ValueError(f"Unsupported amino acid residue for structure features: {residue!r}")

    mol = Chem.MolFromSmiles(AA_SMILES[residue_key])
    if mol is None:
        raise ValueError(
            f"RDKit failed to parse SMILES for residue {residue!r}: "
            f"{AA_SMILES[residue_key]}"
        )

    adjacency = Chem.GetAdjacencyMatrix(mol)
    adj_norm = normalize_adjacency(adjacency)

    num_atoms = adj_norm.shape[0]
    if num_atoms > GRAPH_MAX_ATOMS:
        raise ValueError(
            f"Residue {residue!r} has {num_atoms} atoms, "
            f"exceeding GRAPH_MAX_ATOMS={GRAPH_MAX_ATOMS}."
        )

    charges = PRE_KNOWN_CHARGES[residue_key]
    if len(charges) < num_atoms:
        raise ValueError(
            f"Precomputed charge count for residue {residue!r} "
            f"is smaller than RDKit atom count."
        )

    raw_atom_features = np.asarray(
        [atom_feature(atom) for atom in mol.GetAtoms()],
        dtype=np.float32,
    )
    raw_atom_features = normalize_features(raw_atom_features)

    padded_features = np.zeros(
        (GRAPH_MAX_ATOMS, GRAPH_FEATURE_DIM),
        dtype=np.float32,
    )

    feature_dim_without_charge = min(raw_atom_features.shape[1], GRAPH_FEATURE_DIM - 1)
    padded_features[:num_atoms, :feature_dim_without_charge] = raw_atom_features[
        :, :feature_dim_without_charge
    ]

    # The last channel stores precomputed partial charge.
    for atom_idx in range(num_atoms):
        padded_features[atom_idx, -1] = charges[atom_idx]

    padded_adj = np.zeros(
        (GRAPH_MAX_ATOMS, GRAPH_MAX_ATOMS),
        dtype=np.float32,
    )
    padded_adj[:num_atoms, :num_atoms] = adj_norm.astype(np.float32)

    return padded_features, padded_adj

@lru_cache(maxsize=20)
def residue_template(aa):
    features, adjacency = residue_to_gcn_inputs(aa)
    count = Chem.MolFromSmiles(AA_SMILES[aa.lower()]).GetNumAtoms()
    atom_mask = np.arange(GRAPH_MAX_ATOMS) < count
    return features, adjacency, atom_mask

def sequence_to_gcn_inputs(sequence, max_seq_len=50):
    if not sequence or len(sequence) > max_seq_len:
        raise ValueError("Peptide length must be between 1 and max_len; no silent truncation")
    features=np.zeros((max_seq_len,15,21),dtype=np.float32)
    adjacency=np.zeros((max_seq_len,15,15),dtype=np.float32)
    atom_mask=np.zeros((max_seq_len,15),dtype=bool)
    for i,aa in enumerate(sequence):
        f,a,m=residue_template(aa)
        features[i],adjacency[i],atom_mask[i]=f,a,m
    return features,adjacency,atom_mask

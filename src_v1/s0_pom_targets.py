"""Stage 0b: OpenPOM 256-d embeddings (target_pom_exp{1,2}.npy) + sanity AUROC against the 138 GS-LF labels."""
import sys, os, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np, pandas as pd, torch, dgl
from sklearn.metrics import roc_auc_score
from openpom.feat.graph_featurizer import GraphFeaturizer, GraphConvConstants
from openpom.models.mpnn_pom import MPNNPOMModel

lg = get_logger("s0_pom_targets")
torch.manual_seed(0)
mol = pd.read_parquet(f"{PROC}/molecules.parquet")
Y = np.load(f"{PROC}/labels138.npy")
smiles = mol.smiles.tolist()  # == the CSV's nonStereoSMILES, which is what OpenPOM trained on

feat = GraphFeaturizer()
graphs = feat.featurize(smiles)
bad = [i for i, g in enumerate(graphs) if not hasattr(g, "to_dgl_graph")]
assert not bad, f"featurization failed for {len(bad)} molecules"
dgl_graphs = [g.to_dgl_graph(self_loop=False) for g in graphs]


def build():
    kw = dict(n_tasks=138, batch_size=128, learning_rate=0.001, class_imbalance_ratio=None, loss_aggr_type='sum',
              node_out_feats=100, edge_hidden_feats=75, edge_out_feats=100, num_step_message_passing=5,
              mpnn_residual=True, message_aggregator_type='sum', mode='classification',
              number_atom_features=GraphConvConstants.ATOM_FDIM, number_bond_features=GraphConvConstants.BOND_FDIM,
              n_classes=1, readout_type='set2set', num_step_set2set=3, num_layer_set2set=2,
              ffn_hidden_list=[392, 392], ffn_embeddings=256, ffn_activation='relu', ffn_dropout_p=0.12,
              ffn_dropout_at_input_no_act=False, weight_decay=1e-5, self_loop=False, optimizer_name='adam',
              model_dir=f"{ROOT}/data/cache/pom_tmp", device_name='cpu')
    try:
        return MPNNPOMModel(**kw)
    except Exception as e:
        lg.info(f"class_imbalance_ratio=None rejected ({e!r}); using list of ones")
        kw["class_imbalance_ratio"] = [1.0] * 138
        return MPNNPOMModel(**kw)


for exp in ("exp1", "exp2"):
    path = f"{RAW}/pom_ckpt/{exp}.pt"
    lg.info(f"{exp} sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    net = build().model
    net.load_state_dict(ck["model_state_dict"], strict=True)
    net.eval()
    embs, probs = [], []
    with torch.no_grad():
        for i in range(0, len(dgl_graphs), 128):
            g = dgl.batch(dgl_graphs[i:i + 128])
            proba, logits, e = net(g)
            embs.append(e.numpy()); probs.append(proba.numpy())
    E = np.concatenate(embs).astype(np.float32)
    P = np.concatenate(probs)
    assert E.shape == (4983, 256) and not np.isnan(E).any(), "bad embeddings"
    aucs = [roc_auc_score(Y[:, j], P[:, j]) for j in range(138) if 0 < Y[:, j].sum() < len(Y)]
    np.save(f"{PROC}/target_pom_{exp}.npy", E)
    lg.info(f"{exp}: shape {E.shape}, NaN {int(np.isnan(E).sum())}, std {E.std():.3f}, macro AUROC over {len(aucs)} labels = {np.mean(aucs):.4f} (min {min(aucs):.3f})")

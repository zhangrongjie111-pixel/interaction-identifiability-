"""
把 LP-PDBBind 读成方法需要的 Atom(element, coord) 形式。

⚠️ 防泄漏划分就落在这一步:从 LP-PDBBind 的 split 列读 train/test,
   等于直接继承它处理过的干净划分(即"别自己发明划分"的代码体现)。
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
# Bio.PDB / rdkit 仅 LP-PDBBind loader 需要，惰性导入


@dataclass
class Atom:
    element: str
    coord: np.ndarray            # shape (3,)


@dataclass
class Complex:
    pdbid: str
    protein_atoms: list          # list[Atom]
    ligand_atoms: list           # list[Atom]


@dataclass
class Dataset:
    complexes: list              # list[Complex]
    labels: np.ndarray           # 对应的亲和力 (pKd/pKi)


def _norm_element(sym: str) -> str:
    """PDB 里元素常是大写 (CL, BR),统一成 Cl, Br。"""
    sym = sym.strip()
    return sym[0].upper() + sym[1:].lower() if sym else sym


def _load_protein_atoms(pdb_path: Path):
    from Bio.PDB import PDBParser
    structure = PDBParser(QUIET=True).get_structure("p", str(pdb_path))
    return [
        Atom(_norm_element(a.element), np.array(a.coord, float))
        for a in structure.get_atoms()
    ]


def _load_ligand_atoms(lig_path: Path):
    from rdkit import Chem
    # SDF 在 RDKit 里比 mol2 更稳,优先用
    mol = (
        next(Chem.SDMolSupplier(str(lig_path), removeHs=True), None)
        if lig_path.suffix == ".sdf"
        else Chem.MolFromMol2File(str(lig_path), removeHs=True)
    )
    if mol is None:
        raise ValueError(f"配体解析失败: {lig_path}")
    conf = mol.GetConformer()
    return [
        Atom(a.GetSymbol(), np.array(list(conf.GetAtomPosition(a.GetIdx()))))
        for a in mol.GetAtoms()
    ]


def load_split(split_csv, pdbbind_dir, which) -> Dataset:
    """
    split_csv:   LP-PDBBind 的划分表 (csv)
    pdbbind_dir: 解压后的 PDBbind 结构根目录,每个复合物一个子目录 {pdbid}/
    which:       'train' / 'valid' / 'test'
    """
    # 已核对 LP_PDBBind.csv 真文件:
    ID_COL, LABEL_COL, SPLIT_COL = "Unnamed: 0", "value", "new_split"

    df = pd.read_csv(split_csv)
    df = df[df[SPLIT_COL] == which]

    complexes, labels, skipped = [], [], 0
    for _, row in df.iterrows():
        pid = str(row[ID_COL])
        folder = Path(pdbbind_dir) / pid

        prot = folder / f"{pid}_pocket.pdb"            # 没 pocket 就退回 _protein.pdb
        prot = prot if prot.exists() else folder / f"{pid}_protein.pdb"
        lig = folder / f"{pid}_ligand.sdf"
        lig = lig if lig.exists() else folder / f"{pid}_ligand.mol2"

        try:
            cpx = Complex(pid, _load_protein_atoms(prot), _load_ligand_atoms(lig))
        except Exception:
            skipped += 1                                # 一个坏样本不该拖垮整批
            continue
        complexes.append(cpx)
        labels.append(float(row[LABEL_COL]))

    # 跳过太多会让数据集有偏,务必留意这个数字
    print(f"[{which}] 载入 {len(complexes)} 个,跳过 {skipped} 个")
    return Dataset(complexes, np.array(labels))


# ═══════════════════════════════════════════════════════════════
# Atom3D LBA 适配器
# ═══════════════════════════════════════════════════════════════

def _rebuild_df(atom_dict):
    """从 atom3d LMDB 的序列化 dict 手动重建 DataFrame。

    Pandas 3.x 下 str(pd.DataFrame) 返回 '<class 'pandas.DataFrame'>',
    而 LMDB 中存的是 '<class 'pandas.core.frame.DataFrame'>'，
    导致 atom3d 的 LMDBDataset 无法自动重建。此函数绕过该 bug。
    """
    return pd.DataFrame(
        data=atom_dict.get("data", None),
        columns=atom_dict["columns"],
        index=atom_dict.get("index", None),
    )


def load_atom3d_split(lba_dir, which) -> Dataset:
    """
    从 Atom3D LBA 的 LMDB 划分加载数据，转成统一的 Atom / Complex / Dataset。

    lba_dir: 解压后的 LBA 根目录，内含 train/ val/ test/ 子目录（LMDB 格式）
    which:   'train' / 'val' / 'test'

    LBA 每个 LMDB entry:
      - atoms_pocket: DataFrame — 结合口袋蛋白原子（距配体 ≤6Å）
      - atoms_ligand: DataFrame — 配体原子
      - id: str — PDB 编号
      - scores: dict — {'neglog_aff': float} 即 pK 标签
    """
    import lmdb, gzip, io, json as _json

    lba_dir = Path(lba_dir)
    # Atom3D 解压后结构：{lba_dir}/split-by-sequence-identity-30/data/{which}/
    if (lba_dir / which).is_dir():
        lmdb_path = lba_dir / which
    elif (lba_dir / "split-by-sequence-identity-30" / "data" / which).is_dir():
        lmdb_path = lba_dir / "split-by-sequence-identity-30" / "data" / which
    elif (lba_dir / "data" / which).is_dir():
        lmdb_path = lba_dir / "data" / which
    else:
        raise FileNotFoundError(
            f"找不到 LBA split 目录。已尝试:\n"
            f"  {lba_dir / which}\n"
            f"  {lba_dir / 'split-by-sequence-identity-30' / 'data' / which}\n"
            f"  {lba_dir / 'data' / which}"
        )

    if not lmdb_path.exists():
        raise FileNotFoundError(f"LMDB 目录不存在: {lmdb_path}")

    env = lmdb.open(str(lmdb_path), max_readers=1, readonly=True,
                    lock=False, readahead=False, meminit=False)

    # 探测序列化格式（json 或 msgpack）
    deserialize = None
    with env.begin(write=False) as txn:
        fmt = txn.get(b"serialization_format")
        if fmt is not None:
            fmt = fmt.decode()
            if fmt == "json":
                deserialize = _json.loads
            elif fmt == "msgpack":
                import msgpack
                deserialize = lambda b: msgpack.unpackb(b, raw=False)

    if deserialize is None:
        raise RuntimeError(f"不支持的 LMDB 序列化格式: {fmt}")

    complexes, labels, skipped = [], [], 0

    with env.begin(write=False) as txn:
        num_examples = int(txn.get(b"num_examples"))
        for index in range(num_examples):
            compressed = txn.get(str(index).encode())
            buf = io.BytesIO(compressed)
            with gzip.GzipFile(fileobj=buf, mode="rb") as f:
                serialized = f.read()

            try:
                item = deserialize(serialized)
            except Exception:
                skipped += 1
                continue

            if item is None:
                skipped += 1
                continue

            try:
                pid = str(item["id"])

                # ── 蛋白侧（结合口袋，距配体 ≤6Å） ──
                pocket_df = _rebuild_df(item["atoms_pocket"])
                protein_atoms = []
                for _, row in pocket_df.iterrows():
                    elem = _norm_element(str(row["element"]))
                    coord = np.array([row["x"], row["y"], row["z"]], dtype=float)
                    protein_atoms.append(Atom(elem, coord))

                # ── 配体侧 ──
                lig_df = _rebuild_df(item["atoms_ligand"])
                ligand_atoms = []
                for _, row in lig_df.iterrows():
                    elem = _norm_element(str(row["element"]))
                    coord = np.array([row["x"], row["y"], row["z"]], dtype=float)
                    ligand_atoms.append(Atom(elem, coord))

                # ── 标签 (pK) ──
                label = float(item["scores"]["neglog_aff"])

                complexes.append(Complex(pid, protein_atoms, ligand_atoms))
                labels.append(label)

            except Exception:
                skipped += 1
                continue

    print(f"[{which}] 载入 {len(complexes)} 个,跳过 {skipped} 个")
    return Dataset(complexes, np.array(labels, dtype=float))

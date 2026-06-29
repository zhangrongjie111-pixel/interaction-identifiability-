"""
所有方法的统一接口与两个起步考生。

设计原则:特征化 + 训练 + 预测属于每个方法自己;评测代码只认 fit/predict。
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor


class AffinityPredictor:
    """统一接口:每个方法都必须提供 fit 和 predict 两个动作。"""

    def fit(self, train_complexes, train_labels):
        raise NotImplementedError

    def predict(self, complexes):
        raise NotImplementedError


class MeanBaseline(AffinityPredictor):
    """最朴素的对照:不看结构,永远预测训练集均值。它是 RMSE 的地板。"""

    def fit(self, train_complexes, train_labels):
        # 只算并缓存这一个数;train_complexes 根本没用上
        self.mean_ = float(np.mean(train_labels))

    def predict(self, complexes):
        return np.full(len(complexes), self.mean_)


class RFScore(AffinityPredictor):
    """
    RF-Score 风格:把复合物表示成 (蛋白元素, 配体元素) 对在 cutoff 内的接触计数,
    得到定长向量,再用随机森林回归。
    """

    ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]  # 固定集合 + 固定顺序

    def __init__(self, cutoff=12.0, n_estimators=500, random_state=0):
        self.cutoff = cutoff
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )

    def _featurize(self, complex):
        counts = {(p, l): 0 for p in self.ELEMENTS for l in self.ELEMENTS}  # 81 个槽,全置 0
        for P in complex.protein_atoms:
            if P.element not in self.ELEMENTS:
                continue
            for L in complex.ligand_atoms:
                if L.element not in self.ELEMENTS:
                    continue
                if np.linalg.norm(P.coord - L.coord) <= self.cutoff:
                    counts[(P.element, L.element)] += 1
        # 固定顺序输出 -> 向量长度与顺序对所有复合物都一致
        return [counts[(p, l)] for p in self.ELEMENTS for l in self.ELEMENTS]

    def fit(self, train_complexes, train_labels):
        X = [self._featurize(c) for c in train_complexes]
        self.model.fit(X, train_labels)

    def predict(self, complexes):
        X = [self._featurize(c) for c in complexes]
        return self.model.predict(X)


class LigandOnly(AffinityPredictor):
    """
    记忆探测对照：只用配体自身的原子（配体-配体接触对），完全不看蛋白。

    若 LigandOnly ≈ RFScore，说明 RFScore 的分主要靠配体偏倚（分子大小、复杂度等），
    而非真在用蛋白-配体相互作用——这是一个关键的公平性检验。
    """
    ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]

    def __init__(self, cutoff=12.0, n_estimators=500, random_state=0):
        self.cutoff = cutoff
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )
        idx = {e: i for i, e in enumerate(self.ELEMENTS)}
        self._idx = idx
        self._pairs = [(a, b) for a in self.ELEMENTS for b in self.ELEMENTS
                       if idx[a] <= idx[b]]                  # 无序对，去重 → 45 维

    def _featurize(self, complex):
        counts = {p: 0 for p in self._pairs}
        atoms = [a for a in complex.ligand_atoms if a.element in self.ELEMENTS]
        n = len(atoms)
        for i in range(n):
            ci = atoms[i].coord
            for j in range(i + 1, n):                        # i<j：不数自己、天然不重复
                if np.linalg.norm(ci - atoms[j].coord) <= self.cutoff:
                    e1, e2 = atoms[i].element, atoms[j].element
                    key = (e1, e2) if self._idx[e1] <= self._idx[e2] else (e2, e1)
                    counts[key] += 1
        return [counts[p] for p in self._pairs]

    def fit(self, train_complexes, train_labels):
        self.model.fit([self._featurize(c) for c in train_complexes], train_labels)

    def predict(self, complexes):
        return self.model.predict([self._featurize(c) for c in complexes])


class ProteinOnly(AffinityPredictor):
    """
    记忆探测对照：只用蛋白口袋自身的原子（蛋白-蛋白接触对），完全不看配体。

    与 LigandOnly 对称——一个只看配体偏倚，一个只看口袋偏倚。
    若 ProteinOnly 也有显著排序力，说明口袋大小/形状携带了配体亲和力的信号。
    """
    ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]

    def __init__(self, cutoff=12.0, n_estimators=500, random_state=0):
        self.cutoff = cutoff
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )
        idx = {e: i for i, e in enumerate(self.ELEMENTS)}
        self._idx = idx
        self._pairs = [(a, b) for a in self.ELEMENTS for b in self.ELEMENTS
                       if idx[a] <= idx[b]]                  # 无序对，去重 → 45 维

    def _featurize(self, complex):
        counts = {p: 0 for p in self._pairs}
        atoms = [a for a in complex.protein_atoms if a.element in self.ELEMENTS]
        n = len(atoms)
        for i in range(n):
            ci = atoms[i].coord
            for j in range(i + 1, n):
                if np.linalg.norm(ci - atoms[j].coord) <= self.cutoff:
                    e1, e2 = atoms[i].element, atoms[j].element
                    key = (e1, e2) if self._idx[e1] <= self._idx[e2] else (e2, e1)
                    counts[key] += 1
        return [counts[p] for p in self._pairs]

    def fit(self, train_complexes, train_labels):
        self.model.fit([self._featurize(c) for c in train_complexes], train_labels)

    def predict(self, complexes):
        return self.model.predict([self._featurize(c) for c in complexes])

"""
Algorithme ADI (Autodidactic Iteration).
Port de: cpp_original/exec/trainer_cube.cc

Différences vs C++ :
  - Pondération des samples W(xi) = 1/D(xi)  (papier, absent du C++)
  - Optimiseur RMSProp (papier) au lieu de Rprop (C++)
  - Batching GPU via tenseurs PyTorch
  - Checkpoints .pt avec torch.save
  - Replay buffer + réseau cible (Deep Q-Learning, Goldenchtein et al. 2026)
"""

from __future__ import annotations

import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

from deepcube.cube import Cube, Move, N_MOVES, INVERSE_MOVE
from deepcube.model import DeepCubeNet


# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """
    Buffer circulaire FIFO pour stocker les transitions ADI.

    Stocke jusqu'à max_size échantillons. Quand le buffer est plein,
    les plus anciens sont écrasés (politique FIFO circulaire).

    Utilité : en tirant des mini-batches aléatoires sur l'historique,
    on brise la corrélation temporelle entre échantillons consécutifs
    et on évite que le réseau n'oublie les états vus dans les itérations
    précédentes (catastrophic forgetting).
    """

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._states: np.ndarray | None = None
        self._values: np.ndarray | None = None
        self._policies: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._size = 0
        self._ptr = 0

    def add(
        self,
        states: np.ndarray,
        target_values: np.ndarray,
        target_policies: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        """Ajoute un batch au buffer (écrase les plus anciens si plein)."""
        n = len(states)
        if self._states is None:
            self._states = np.empty((self.max_size, states.shape[1]), dtype=np.float32)
            self._values = np.empty(self.max_size, dtype=np.float32)
            self._policies = np.empty(self.max_size, dtype=np.int64)
            self._weights = np.empty(self.max_size, dtype=np.float32)

        end = self._ptr + n
        if end <= self.max_size:
            self._states[self._ptr:end] = states
            self._values[self._ptr:end] = target_values
            self._policies[self._ptr:end] = target_policies
            self._weights[self._ptr:end] = weights
        else:
            # Débordement : découpe en deux tranches circulaires
            first = self.max_size - self._ptr
            second = n - first
            self._states[self._ptr:] = states[:first]
            self._values[self._ptr:] = target_values[:first]
            self._policies[self._ptr:] = target_policies[:first]
            self._weights[self._ptr:] = weights[:first]
            self._states[:second] = states[first:]
            self._values[:second] = target_values[first:]
            self._policies[:second] = target_policies[first:]
            self._weights[:second] = weights[first:]

        self._ptr = end % self.max_size
        self._size = min(self._size + n, self.max_size)

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tire batch_size échantillons uniformément au hasard (avec remise)."""
        idx = np.random.randint(0, self._size, size=batch_size)
        return (
            self._states[idx],
            self._values[idx],
            self._policies[idx],
            self._weights[idx],
        )

    def __len__(self) -> int:
        return self._size


# ---------------------------------------------------------------------------
# Génération des données d'entraînement
# ---------------------------------------------------------------------------

def _generate_batch(
    model: DeepCubeNet,
    device: torch.device,
    k: int,
    l: int,
    l_min: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Génère des samples ADI avec un seul forward pass batché (GPU-friendly).

    Doit être appelé avec le réseau CIBLE (target_model), pas le réseau
    en cours d'entraînement, pour éviter le bootstrapping instable.

    Phase CPU : génère tous les cubes et leurs n*12 états successeurs.
    Phase GPU : un seul forward pass (n*12, 480) → valeurs.
    Phase CPU : calcule les cibles Bellman et sélectionne le meilleur mouvement.

    Profondeur variable : chaque cube est mélangé jusqu'à une profondeur
    tirée aléatoirement dans [l_min, l]. Le batch size n varie donc entre
    k*l_min et k*l selon les tirages (en moyenne k*(l_min+l)/2).

    Exploitation des trajectoires : enregistre le mouvement de mélange m_d
    appliqué à chaque état. Le mouvement inverse INVERSE_MOVE[m_d] est le
    premier pas exact sur le chemin de solution (ground truth policy).
    Ce signal supplémentaire est retourné dans `known_policies`.

    Retourne :
      states         (n, 480)  float32   — n variable ∈ [k*l_min, k*l]
      target_values  (n,)      float32
      target_policies(n,)      int64     — argmax Bellman
      weights        (n,)      float32
      known_policies (n,)      int64     — INVERSE_MOVE[m_d], politique exacte
    """
    # Profondeur aléatoire par cube : [l_min, l]
    depths = np.random.randint(l_min, l + 1, size=k)
    n = int(depths.sum())

    states = np.empty((n, 480), dtype=np.float32)
    successors = np.empty((n, N_MOVES, 480), dtype=np.float32)
    is_solved = np.zeros((n, N_MOVES), dtype=bool)
    weights = np.empty(n, dtype=np.float32)
    known_policies = np.empty(n, dtype=np.int64)

    # --- Phase CPU : génération des états ---
    idx = 0
    for i in range(k):
        cube = Cube()
        for d in range(1, depths[i] + 1):
            move = Move(np.random.randint(N_MOVES))
            cube.rotate(move)
            states[idx] = cube.get_state()
            weights[idx] = 1.0 / d
            known_policies[idx] = int(INVERSE_MOVE[move])
            for m in range(N_MOVES):
                successors[idx, m], is_solved[idx, m] = cube.get_state_and_solved_after(Move(m))
            idx += 1

    # --- Phase GPU : un seul forward pass batché ---
    # Reshape (n*12, 480) pour le forward, puis (n, 12)
    succ_flat = successors.reshape(n * N_MOVES, 480)
    succ_t = torch.from_numpy(succ_flat).to(device)

    model.eval()
    with torch.no_grad():
        v_flat, _ = model(succ_t)               # (n*12, 1)
    v_next = v_flat.squeeze(1).cpu().numpy().reshape(n, N_MOVES)  # (n, 12)

    # --- Phase CPU : cibles Bellman bornées dans [0, 1] ---
    # Formulation 1/(1+d) : si le successeur est à distance d' de la solution,
    # la cible courante est 1/(1+(d'+1)) = v_next / (1 + v_next).
    # Cohérent avec le pré-entraînement supervisé (target = 1/(1+d)).
    # Clip à 0 pour robustesse si le réseau sort une valeur négative.
    v_safe = np.maximum(v_next, 0.0)
    targets = np.where(is_solved, 1.0, v_safe / (1.0 + v_safe))  # (n, 12), ∈ (0, 1]
    best = targets.argmax(axis=1)                        # (n,)

    target_values = targets[np.arange(n), best].astype(np.float32)
    target_policies = best.astype(np.int64)

    return states, target_values, target_policies, weights, known_policies


# ---------------------------------------------------------------------------
# Mise à jour du réseau
# ---------------------------------------------------------------------------

def _train_step(
    model: DeepCubeNet,
    optimizer: torch.optim.Optimizer,
    states: np.ndarray,
    target_values: np.ndarray,
    target_policies: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
) -> tuple[float, float]:
    """
    Un pas de gradient. Retourne (value_loss, policy_loss).

    Les deux losses sont pondérées par W = 1/D (inverse de la profondeur).
    """
    x = torch.from_numpy(states).to(device)
    tv = torch.from_numpy(target_values).to(device)
    tp = torch.from_numpy(target_policies).to(device)
    w = torch.from_numpy(weights).to(device)

    model.train()
    optimizer.zero_grad()

    # BF16 autocast sur CUDA uniquement (A2/Ampere supporte BF16 nativement)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
        value_pred, policy_logits = model(x)
        value_pred = value_pred.squeeze(1)          # (B,)

        # MSE pondérée (value head)
        value_loss = (w * (value_pred - tv) ** 2).mean()

        # Cross-entropie pondérée (policy head)
        ce = F.cross_entropy(policy_logits, tp, reduction="none")  # (B,)
        policy_loss = (w * ce).mean()

        loss = value_loss + policy_loss

    loss.backward()
    optimizer.step()

    return value_loss.item(), policy_loss.item()


# ---------------------------------------------------------------------------
# Pré-entraînement supervisé
# ---------------------------------------------------------------------------

def _pretrain_supervised(
    model: DeepCubeNet,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    n_epochs: int,
    k: int,
    l: int,
    log_every: int = 10,
) -> None:
    """
    Pré-entraînement supervisé avant l'ADI (Goldenchtein et al. 2026, §4).

    Génère k*l états par epoch en mélangeant depuis le résolu. Les cibles
    sont déterministes grâce à la connaissance de la séquence de mélange :
      - value  : 1/(1+d)  bornée dans (0, 1] — décroît avec la profondeur
      - policy : INVERSE_MOVE[m_d] — premier pas de solution exact
      - weight : 1/d — cohérent avec l'ADI

    Ce warm-start donne au réseau deux propriétés avant même le premier pas
    d'ADI :
      1. Un ordre de valeur correct  (résolu > proche > loin de la solution)
      2. Une politique initiale sensée (inverser le dernier mouvement)

    Sans ce pré-entraînement, l'ADI part d'un réseau aléatoire dont les
    cibles Bellman sont elles-mêmes aléatoires, ce qui crée un cercle vicieux
    difficile à briser (valeurs divergentes, collapse de la politique).

    Args:
        model:      réseau principal à pré-entraîner (modifié en place).
        optimizer:  optimiseur associé.
        device:     dispositif PyTorch.
        n_epochs:   nombre d'epochs (un pas de gradient par epoch).
        k:          cubes générés par epoch.
        l:          profondeur de mélange maximale par cube.
        log_every:  fréquence d'affichage.

    Returns:
        Liste de tuples (epoch, value_loss, policy_loss).
    """
    print(f"=== Pré-entraînement supervisé : {n_epochs} epochs | k={k} | l={l} ===")
    history: list[tuple[int, float, float]] = []
    n = k * l
    for epoch in range(1, n_epochs + 1):
        states = np.empty((n, 480), dtype=np.float32)
        target_values = np.empty(n, dtype=np.float32)
        target_policies = np.empty(n, dtype=np.int64)
        weights = np.empty(n, dtype=np.float32)

        idx = 0
        for _ in range(k):
            cube = Cube()
            for d in range(1, l + 1):
                move = Move(np.random.randint(N_MOVES))
                cube.rotate(move)
                states[idx] = cube.get_state()
                target_values[idx] = 1.0 / (1.0 + d)
                target_policies[idx] = int(INVERSE_MOVE[move])
                weights[idx] = 1.0 / d
                idx += 1

        v_loss, p_loss = _train_step(
            model, optimizer, states, target_values, target_policies, weights, device
        )
        history.append((epoch, v_loss, p_loss))

        if epoch % log_every == 0 or epoch == 1:
            print(
                f"  Pretrain {epoch:5d}/{n_epochs}"
                f" | value_loss={v_loss:.6f} | policy_loss={p_loss:.6f}"
            )

    print("=== Pré-entraînement terminé ===")
    return history


# ---------------------------------------------------------------------------
# Exploitation des trajectoires MCTS
# ---------------------------------------------------------------------------

def _trajectory_samples_from_solution(
    cube_init: Cube,
    solution: list[Move],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extrait les samples d'entraînement de tous les états intermédiaires
    sur le chemin solution trouvé par MCTS.

    Pour l'état à la position i du chemin (distance d = n - i de la solution) :
      - value_target  = 1/(1+d)  — même cible que l'ADI et le pré-entraînement
      - policy_target = solution[i] — prochain mouvement connu avec certitude
      - weight        = 1/d      — cohérent avec l'ADI

    Ces cibles sont déterministes (chemin exact connu), ce qui en fait un
    signal plus fort que les cibles Bellman estimées par l'ADI.

    Args:
        cube_init : cube mélangé à résoudre (non modifié).
        solution  : séquence de Move renvoyée par search.solve().

    Retourne :
        states          (n, 480)  float32
        target_values   (n,)      float32
        target_policies (n,)      int64
        weights         (n,)      float32
    """
    n = len(solution)
    states = np.empty((n, 480), dtype=np.float32)
    target_values = np.empty(n, dtype=np.float32)
    target_policies = np.empty(n, dtype=np.int64)
    weights = np.empty(n, dtype=np.float32)

    cube = cube_init.copy()
    for i, move in enumerate(solution):
        d = n - i  # pas restants jusqu'à la solution
        states[i] = cube.get_state()
        target_values[i] = 1.0 / (1.0 + d)
        target_policies[i] = int(move)
        weights[i] = 1.0 / d
        cube.rotate(move)
    # cube est maintenant résolu (vérifié implicitement par solve())

    return states, target_values, target_policies, weights


def _collect_mcts_trajectories(
    model: DeepCubeNet,
    device: torch.device,
    k: int,
    scramble_min: int,
    scramble_max: int,
    max_simulations: int,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Tente de résoudre k cubes mélangés via MCTS et exploite les trajectoires
    des solutions trouvées (Goldenchtein et al. 2026, §6.1).

    Quand MCTS résout un cube en n coups, tous les n états intermédiaires du
    chemin solution sont ajoutés comme samples d'entraînement, multipliant
    le signal utile par n sans forward GPU supplémentaire.

    Utilise `model` en mode eval — passer `target_model` depuis la boucle
    d'entraînement pour ne pas perturber le réseau principal.

    Args:
        model:           réseau courant (utilisé en mode eval).
        device:          dispositif PyTorch (identique à celui d'entraînement).
        k:               nombre de cubes à tenter.
        scramble_min:    profondeur minimale de mélange.
        scramble_max:    profondeur maximale de mélange.
        max_simulations: budget MCTS par cube.
        c:               constante d'exploration PUCT.

    Retourne les samples empilés de toutes les trajectoires réussies,
    ou None si aucun cube n'a été résolu.
    """
    from deepcube.search import solve

    all_states:   list[np.ndarray] = []
    all_values:   list[np.ndarray] = []
    all_policies: list[np.ndarray] = []
    all_weights:  list[np.ndarray] = []

    for _ in range(k):
        cube = Cube()
        depth = int(np.random.randint(scramble_min, scramble_max + 1))
        cube.scramble(depth)

        solution = solve(cube, model, device=device,
                         max_simulations=max_simulations, c=c,
                         max_solution_length=depth)

        if solution is None or len(solution) == 0:
            continue

        s, tv, tp, w = _trajectory_samples_from_solution(cube, solution)
        all_states.append(s)
        all_values.append(tv)
        all_policies.append(tp)
        all_weights.append(w)

    if not all_states:
        return None

    return (
        np.concatenate(all_states,   axis=0),
        np.concatenate(all_values,   axis=0),
        np.concatenate(all_policies, axis=0),
        np.concatenate(all_weights,  axis=0),
    )


# ---------------------------------------------------------------------------
# Boucle principale
# ---------------------------------------------------------------------------

def train(
    iterations: int = 2_000_000,
    k: int = 100,
    l: int = 25,
    l_min: int = 1,
    device_str: str = "cpu",
    checkpoint_every: int = 10_000,
    log_every: int = 100,
    buffer_size: int = 25_000,
    target_update_every: int = 100,
    pretrain_epochs: int = 0,
    mcts_every: int = 0,
    mcts_k: int = 10,
    mcts_scramble_min: int = 1,
    mcts_scramble_max: int = 6,
    mcts_simulations: int = 100,
    mcts_c: float = 0.5,
    log_csv: str | None = None,
) -> DeepCubeNet:
    """
    Entraîne le réseau par ADI avec replay buffer et réseau cible.

    Architecture Deep Q-Learning (Goldenchtein et al. 2026) :
      - model        : réseau principal, mis à jour à chaque itération.
      - target_model : copie figée de model, utilisée pour générer les cibles
                       Bellman. Synchronisée avec model toutes les
                       target_update_every itérations.
      - ReplayBuffer : stocke les buffer_size derniers échantillons.
                       Chaque itération tire k*l samples au hasard dans le
                       buffer pour le pas de gradient (au lieu d'entraîner
                       directement sur le batch courant).

    Pourquoi ça stabilise l'entraînement :
      1. Le réseau cible fige le signal de supervision pendant target_update_every
         itérations → évite le cercle vicieux "j'apprends sur mes propres
         erreurs croissantes".
      2. Le replay buffer diversifie les samples de chaque pas de gradient →
         brise la corrélation temporelle et réduit le catastrophic forgetting.
      3. Le pré-entraînement supervisé (si pretrain_epochs > 0) donne un
         warm-start avant l'ADI : valeurs ordonnées + politique initiale sensée.

    Args:
        iterations:           nombre total d'itérations ADI.
        k:                    cubes générés par itération.
        l:                    profondeur de mélange maximale par cube.
        l_min:                profondeur de mélange minimale par cube (défaut : 1).
                              Chaque cube est mélangé jusqu'à une profondeur
                              tirée dans [l_min, l]. Recommandé : 4 (papier).
        device_str:           "cpu" ou "cuda".
        checkpoint_every:     fréquence de sauvegarde (en itérations).
        log_every:            fréquence d'affichage des losses.
        buffer_size:          taille maximale du replay buffer (en samples).
        target_update_every:  fréquence de synchronisation du réseau cible.
        pretrain_epochs:      epochs de pré-entraînement supervisé avant l'ADI
                              (0 = désactivé). Recommandé : 1000.
        mcts_every:           fréquence (en itérations) d'exploitation des
                              trajectoires MCTS (0 = désactivé). Recommandé : 100.
        mcts_k:               cubes à résoudre par run MCTS (défaut : 10).
        mcts_scramble_min:    profondeur minimale de mélange pour le MCTS (défaut : 1).
        mcts_scramble_max:    profondeur maximale de mélange pour le MCTS (défaut : 6).
        mcts_simulations:     budget MCTS par cube (défaut : 100).
        mcts_c:               constante d'exploration PUCT (défaut : 0.5).

    Returns:
        Le modèle principal entraîné.
    """
    device = torch.device(device_str)

    os.makedirs("data", exist_ok=True)

    # --- Fichier CSV de logging (optionnel) ---
    _csv_file = None
    _csv_writer = None
    if log_csv is not None:
        _csv_file = open(log_csv, "w", newline="", buffering=1)  # line-buffered
        _csv_writer = csv.writer(_csv_file)
        _csv_writer.writerow(["phase", "iteration", "value_loss", "policy_loss", "buffer_size"])

    # --- Réseau principal (entraîné) ---
    model = DeepCubeNet().to(device)
    if device.type == "cuda":
        model = torch.compile(model)
    optimizer = torch.optim.RMSprop(model.parameters())

    # --- Réseau cible (figé, utilisé pour générer les cibles Bellman) ---
    target_model = DeepCubeNet().to(device)
    src = model._orig_mod if hasattr(model, "_orig_mod") else model
    target_model.load_state_dict(src.state_dict())
    target_model.eval()

    # --- Replay buffer ---
    buffer = ReplayBuffer(max_size=buffer_size)

    # --- Pré-entraînement supervisé (warm-start avant l'ADI) ---
    if pretrain_epochs > 0:
        pretrain_history = _pretrain_supervised(model, optimizer, device, pretrain_epochs, k, l)
        # Synchroniser le réseau cible avec les poids pré-entraînés
        src = model._orig_mod if hasattr(model, "_orig_mod") else model
        target_model.load_state_dict(src.state_dict())
        if _csv_writer is not None:
            for epoch, v_loss, p_loss in pretrain_history:
                _csv_writer.writerow(["pretrain", epoch, f"{v_loss:.6f}", f"{p_loss:.6f}", 0])

    for it in range(1, iterations + 1):
        # 1. Générer avec le réseau CIBLE → cibles Bellman stables
        states, target_values, target_policies, weights, known_policies = _generate_batch(
            target_model, device, k, l, l_min
        )

        # 2. Stocker dans le buffer — exploitation des trajectoires :
        #    on ajoute DEUX fois les mêmes états :
        #    a) avec la politique Bellman (argmax sur successeurs estimés)
        #    b) avec la politique ground-truth (INVERSE_MOVE[m_d], le vrai 1er
        #       pas du chemin de solution connu grâce à la séquence de mélange)
        #    → double le signal d'entraînement pour la policy head sans GPU
        #    forward supplémentaire, en exploitant le chemin de solution exact
        #    caché dans chaque trajectoire ADI.
        buffer.add(states, target_values, target_policies, weights)
        buffer.add(states, target_values, known_policies, weights)

        # 3. Tirer un batch aléatoire du buffer pour le gradient
        s, tv, tp, w = buffer.sample(k * l)
        v_loss, p_loss = _train_step(model, optimizer, s, tv, tp, w, device)

        # 4. Synchroniser le réseau cible périodiquement
        if it % target_update_every == 0:
            src = model._orig_mod if hasattr(model, "_orig_mod") else model
            target_model.load_state_dict(src.state_dict())

        # 5. Exploitation des trajectoires MCTS (si activé)
        #    Utilise target_model (non compilé, en eval) pour la cohérence avec
        #    l'étape 1. Les cibles sont déterministes (chemin exact connu),
        #    signal plus fort que les cibles Bellman ADI.
        mcts_samples = 0
        if mcts_every > 0 and it % mcts_every == 0:
            mcts_result = _collect_mcts_trajectories(
                target_model, device, mcts_k,
                mcts_scramble_min, mcts_scramble_max,
                mcts_simulations, mcts_c,
            )
            if mcts_result is not None:
                mcts_samples = len(mcts_result[0])
                buffer.add(*mcts_result)

        if it % log_every == 0 or it == 1:
            mcts_tag = f" | mcts={mcts_samples:3d}" if mcts_every > 0 else ""
            print(
                f"Iter {it:8d} | value_loss={v_loss:.6f} | policy_loss={p_loss:.6f}"
                f" | buffer={len(buffer):6d}{mcts_tag}"
            )
            if _csv_writer is not None:
                _csv_writer.writerow(["adi", it, f"{v_loss:.6f}", f"{p_loss:.6f}", len(buffer)])

        if it % checkpoint_every == 0:
            src = model._orig_mod if hasattr(model, "_orig_mod") else model
            path = f"data/model_{it:08d}.pt"
            src.save(path)
            print(f"  → checkpoint saved: {path}")

    if _csv_file is not None:
        _csv_file.close()

    return model

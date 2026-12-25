"""BB84 Quantum Key Distribution and Eavesdropper Detector - Ritesh Raghav"""
import numpy as np
import matplotlib.pyplot as plt
try:
    from qiskit import QuantumCircuit
    from qiskit.primitives import StatevectorSampler
    BACKEND = "Qiskit StatevectorSampler"
except ImportError:
    BACKEND = "NumPy single-qubit simulator"

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
THRESHOLD = 0.11   # abort the key if error rate is above 11%

def make_circuit(bit, prep, meas):
    """Basis 0 = Z, basis 1 = X."""
    qc = QuantumCircuit(1, 1)
    if bit: qc.x(0)          # encode the bit
    if prep: qc.h(0)         # sender uses X basis
    if meas: qc.h(0)         # receiver measures in X basis
    qc.measure(0, 0)
    return qc

def measure(bits, prep, meas, rng):
    """One shot per qubit: a single photon is sent only once."""
    if BACKEND.startswith("Qiskit"):
        circuits = [make_circuit(*s) for s in zip(bits, prep, meas)]
        result = StatevectorSampler(seed=rng).run(circuits, shots=1).result()
        return np.array([int(r.data.c.get_bitstrings()[0]) for r in result])
    out = []
    for b, p, m in zip(bits, prep, meas):
        state = np.eye(2)[b]
        if p: state = H @ state
        if m: state = H @ state
        out.append(int(rng.random() < abs(state[1]) ** 2))
    return np.array(out)

def run_bb84(n=2000, p_eve=0.0, noise=0.0, seed=42):
    rng = np.random.default_rng(seed)
    a_bits, a_bases, b_bases, e_bases = rng.integers(0, 2, (4, n))
    bits, bases = a_bits.copy(), a_bases.copy()
    # Eve: intercept, measure, resend
    hit = rng.random(n) < p_eve
    if hit.any():
        bits[hit] = measure(a_bits[hit], a_bases[hit], e_bases[hit], rng)
        bases[hit] = e_bases[hit]
    b_bits = measure(bits, bases, b_bases, rng)
    b_bits ^= (rng.random(n) < noise).astype(int)   # simple channel bit-flip noise
    # Sifting: keep positions where bases match
    keep = a_bases == b_bases
    a_key, b_key = a_bits[keep], b_bits[keep]
    # Reveal 25% of the sifted key to estimate errors, then discard those bits
    check = np.zeros(len(a_key), bool)
    check[rng.choice(len(a_key), len(a_key) // 4, replace=False)] = True
    qber = float(np.mean(a_key[check] != b_key[check]))
    return dict(sifted=len(a_key), qber=qber, safe=qber <= THRESHOLD,
                a_key=a_key[~check], b_key=b_key[~check])

def xor_text(data, key):
    """One-time pad on bytes."""
    stream = np.packbits(key[:len(data) * 8]).tobytes()
    assert len(stream) == len(data), "key too short"
    return bytes(d ^ k for d, k in zip(data, stream))

def main():
    lines = [f"Backend: {BACKEND}", "Scenario               Sifted  QBER    Decision"]
    for name, eve, noise in [("Ideal, no Eve", 0, 0), ("2% noise, no Eve", 0, .02),
                             ("Eve intercepts 25%", .25, 0), ("Eve intercepts 50%", .5, 0),
                             ("Eve intercepts 100%", 1, 0)]:
        r = run_bb84(p_eve=eve, noise=noise)
        lines.append(f"{name:<23}{r['sifted']:<8}{r['qber']*100:5.1f}%  {'ACCEPT' if r['safe'] else 'ABORT'}")
    r = run_bb84()
    cipher = xor_text(b"HELLO 1M1B", r["a_key"])
    lines += ["", f"Encrypted: {cipher.hex()}", f"Decrypted: {xor_text(cipher, r['b_key']).decode()}"]
    text = "\n".join(lines)
    print(text)

    p = np.linspace(0, 1, 11)
    q = [np.mean([run_bb84(p_eve=x, seed=s)["qber"] for s in range(10)]) * 100 for x in p]
    plt.figure(figsize=(8, 4.2))
    plt.plot(p * 100, q, "o-", label="Simulated (mean of 10 runs)")
    plt.plot(p * 100, p * 25, "--", label="Theory: 25% x intercept rate")
    plt.axhline(11, color="red", label="11% abort threshold")
    plt.xlabel("Qubits intercepted by Eve (%)"); plt.ylabel("QBER (%)")
    plt.legend(); plt.tight_layout(); plt.savefig("qber_plot.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(8, 3))
    for y, (label, gates) in enumerate([("bit 0, Z basis", ["M"]), ("bit 1, Z basis", ["X", "M"]),
                                        ("bit 0, X basis", ["H", "H", "M"]), ("bit 1, X basis", ["X", "H", "H", "M"])]):
        ax.plot([0, 5], [-y, -y], "k", lw=1); ax.text(-.2, -y, label, ha="right", va="center")
        for i, g in enumerate(gates):
            ax.text(i + .7, -y, g, ha="center", va="center", bbox=dict(fc="#cfe2ff", pad=6))
    ax.set_xlim(-1.8, 5.2); ax.set_ylim(-3.6, .6); ax.axis("off")
    ax.set_title("Circuits when Alice and Bob use the same basis")
    plt.tight_layout(); plt.savefig("circuits.png", dpi=150); plt.close()
    return text

if __name__ == "__main__":
    open("results.txt", "w").write(main())

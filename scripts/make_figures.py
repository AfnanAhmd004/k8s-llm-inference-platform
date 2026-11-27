"""Draw the architecture figures in docs/figures/.  Run: python scripts/make_figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
NAVY, ORANGE, TEAL, GREY, INK = "#14263F", "#D9822B", "#2A7F8E", "#5B6670", "#1D2330"
PANEL, CARD = "#F3F5F8", "#FFFFFF"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def canvas(w, h, title, subtitle=None):
    fig, ax = plt.subplots(figsize=(w, h), dpi=160)
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    ax.text(2, h * 10 - 3, title, fontsize=15, fontweight="bold", color=NAVY, va="top")
    if subtitle:
        ax.text(2, h * 10 - 7.4, subtitle, fontsize=10, color=GREY, va="top")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), edge=NAVY, fill=CARD, title_color=None, lw=1.4, size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=fill, ec=edge, lw=lw))
    ax.text(x + 1.6, y + h - 2.2, title, fontsize=size, fontweight="bold",
            color=title_color or edge, va="top")
    for i, line in enumerate(lines):
        ax.text(x + 1.6, y + h - 5.6 - i * 2.9, line, fontsize=8.8, color=INK, va="top")


def panel(ax, x, y, w, h, label, edge=GREY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2",
                                fc=PANEL, ec=edge, lw=1.1, ls=(0, (4, 3))))
    ax.text(x + 1.8, y + h - 1.8, label, fontsize=9.5, color=edge, fontweight="bold", va="top")


def arrow(ax, p, q, label=None, color=GREY, offset=(0, 1.4), rad=0.0, style="-|>", ls="-", ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=color, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if label:
        mx, my = (p[0] + q[0]) / 2 + offset[0], (p[1] + q[1]) / 2 + offset[1]
        ax.text(mx, my, label, fontsize=8.6, color=color, ha=ha, va="bottom")


def fig_architecture():
    fig, ax = canvas(13, 6.2, "End-to-end architecture on AWS",
                     "Browser chat app → vLLM OpenAI-compatible server → model runtime → NVIDIA T4 GPU, all in Docker on one EC2 G4 instance")
    box(ax, 1, 25, 19, 13, "Browser", ["chat over HTTPS", "streamed tokens"], edge=TEAL)
    panel(ax, 24, 3, 105, 47.5, "AWS EC2 G4 instance (g4dn) · Ubuntu 22.04 · Docker + NVIDIA Container Toolkit")
    box(ax, 28, 26, 23, 18, "Streamlit", ["chat_app.py", "history, settings", "llm_client (SSE)", "port 8501"], edge=TEAL)
    box(ax, 64, 26, 25, 18, "vLLM server", ["OpenAI-compatible API", "/v1/chat/completions", "continuous batching", "PagedAttention KV cache"], edge=ORANGE)
    box(ax, 101, 26, 25, 18, "Model runtime", ["PyTorch + CUDA", "fp16 (T4: no bf16)", "Hugging Face model", "tokenizer"], edge=NAVY)
    box(ax, 101, 6, 25, 14, "NVIDIA T4 GPU", ["16 GB GDDR6", "weights + KV cache"], edge=NAVY, fill="#EAF0F7")
    box(ax, 64, 6, 25, 14, "HF cache volume", ["/root/.cache/huggingface", "kept across restarts"], edge=GREY)
    arrow(ax, (20, 31.5), (28, 31.5), color=TEAL)
    ax.text(24, 33.2, ":8501", fontsize=8.6, color=TEAL, ha="center", bbox=dict(fc="white", ec="none", pad=0.6))
    arrow(ax, (51, 38), (64, 38), "request", color=ORANGE)
    arrow(ax, (64, 32), (51, 32), "SSE tokens", color=ORANGE, offset=(0, -3.4))
    arrow(ax, (89, 35), (101, 35), "generate", color=NAVY)
    arrow(ax, (113.5, 26), (113.5, 20), color=NAVY)
    arrow(ax, (76.5, 26), (76.5, 20), color=GREY, style="<|-|>")
    fig.savefig(OUT / "architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_cluster():
    fig, ax = canvas(13, 7.8, "RKE2 cluster topology",
                     "Control plane on a tainted CPU node; inference on GPU agents; Rancher for central management and monitoring")
    box(ax, 3, 52, 30, 14, "Rancher", ["cluster management", "monitoring: Prometheus,", "DCGM GPU metrics"], edge=TEAL)
    panel(ax, 3, 4, 34, 43, "Control-plane node (CPU)")
    box(ax, 6, 30, 28, 11, "kube-apiserver", ["auth, RBAC, admission"], edge=NAVY)
    box(ax, 6, 17, 13, 11, "etcd", ["snapshots", "every 6 h"], edge=NAVY, size=10)
    box(ax, 21, 17, 13, 11, "scheduler", ["GPU-aware", "placement"], edge=NAVY, size=10)
    box(ax, 6, 6, 28, 9, "controller-manager", ["replicas, node lifecycle"], edge=NAVY, size=10)
    for i, x0 in enumerate((46, 88)):
        panel(ax, x0, 4, 39, 62, f"GPU agent {i + 1} · EC2 g4dn.xlarge")
        box(ax, x0 + 3, 49, 33, 11, "kubelet + containerd", ["nvidia runtime class"], edge=NAVY, size=10)
        box(ax, x0 + 3, 36, 33, 10, "NVIDIA device plugin", ["advertises nvidia.com/gpu"], edge=GREY, size=10)
        box(ax, x0 + 3, 21, 33, 12, "vLLM pod", ["InferenceService replica", "limits: nvidia.com/gpu: 1"], edge=ORANGE)
        box(ax, x0 + 3, 7, 15.5, 11, "chat-ui pod", ["Streamlit"], edge=TEAL, size=9.5)
        box(ax, x0 + 20.5, 7, 15.5, 11, "T4 GPU", ["16 GB"], edge=NAVY, fill="#EAF0F7", size=9.5)
    arrow(ax, (28, 52), (28, 41), color=TEAL)
    ax.text(29.5, 48.4, "manages", fontsize=8.6, color=TEAL)
    arrow(ax, (34, 35.5), (49, 54.5), color=GREY, rad=-0.2)
    for i, word in enumerate(("watch,", "bind pods", "on all", "agents")):
        ax.text(41.5, 31 - i * 2.3, word, fontsize=8.6, color=GREY, ha="center")
    fig.savefig(OUT / "rke2-cluster.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_operator():
    fig, ax = canvas(13, 6.0, "InferenceService operator: reconcile loop",
                     "A custom resource describes the model; the kopf controller owns the Deployment and Service and reports status back")
    box(ax, 2, 32, 26, 14, "InferenceService CR", ["model, replicas,", "gpusPerReplica, dtype", "kubectl / Helm"], edge=TEAL)
    box(ax, 33, 32, 21, 14, "kube-apiserver", ["CRD schema check", "RBAC"], edge=NAVY)
    box(ax, 60, 32, 24, 14, "Operator (kopf)", ["create / update /", "resume handlers", "own ServiceAccount"], edge=ORANGE)
    box(ax, 91, 32, 35, 14, "Build + apply children", ["Deployment vllm-<name>", "Service vllm-<name>", "owner refs → garbage collection"], edge=ORANGE)
    box(ax, 2, 8, 46, 15, "Status timer (every 30 s)", ["reads readyReplicas of the Deployment", "phase: Pending / Degraded / Ready /", "ScaledToZero"], edge=ORANGE)
    box(ax, 57, 8, 29, 15, "Invalid spec", ["status.phase = Invalid", "PermanentError: no retry", "until the spec changes"], edge="#B23A3A", title_color="#B23A3A")
    box(ax, 91, 8, 35, 15, "Pods on GPU nodes", ["scheduler binds them", "nvidia.com/gpu requests", "probes on /health"], edge=NAVY)
    arrow(ax, (28, 39), (33, 39), "apply", offset=(0, 1.0))
    arrow(ax, (54, 39), (60, 39), "watch", offset=(0, 1.0))
    arrow(ax, (84, 39), (91, 39), "valid", offset=(0, 1.0))
    arrow(ax, (72, 32), (72, 23), "invalid", color="#B23A3A", offset=(1.2, -0.8), ha="left")
    arrow(ax, (108.5, 32), (108.5, 23), "create / patch", offset=(1.2, -0.8), ha="left")
    ax.plot([108.5, 108.5, 25, 25], [8, 4, 4, 7.4], color=GREY, lw=1.4)
    arrow(ax, (25, 6.9), (25, 8), color=GREY)
    ax.text(66, 4.6, "ready replica count", fontsize=8.6, color=GREY, ha="center")
    arrow(ax, (43.5, 23), (43.5, 32), "status patch", color=TEAL, offset=(1.2, -0.8), ha="left")
    fig.savefig(OUT / "operator-reconcile.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_sequence():
    fig, ax = canvas(13, 6.4, "Request path for one chat turn",
                     "Tokens stream back as server-sent events, so the first words show before generation ends")
    actors = [("User browser", 12, TEAL), ("Streamlit app", 44, TEAL), ("vLLM server", 80, ORANGE), ("GPU", 114, NAVY)]
    top, bottom = 45, 2
    for name, x, c in actors:
        box(ax, x - 11, top, 22, 6, name, edge=c, size=10)
        ax.plot([x, x], [top, bottom], color="#C9CFD6", lw=1.2, ls=(0, (3, 3)))
    steps = [
        (12, 44, "1  prompt via chat input", TEAL),
        (44, 80, "2  POST /v1/chat/completions  stream=true", ORANGE),
        (80, 114, "3  tokenise, join running batch", NAVY),
        (114, 80, "4  prefill, then one decode step per token", NAVY),
        (80, 44, "5  data: {delta} … (SSE)", ORANGE),
        (44, 12, "6  render each delta as it arrives", TEAL),
        (80, 44, "7  data: [DONE]", ORANGE),
        (44, 12, "8  show first-token and total latency", TEAL),
    ]
    for i, (a, b, label, c) in enumerate(steps):
        y = 39 - i * 4.8
        arrow(ax, (a, y), (b, y), label, color=c, offset=(0, 0.5))
    fig.savefig(OUT / "request-sequence.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_architecture()
    fig_cluster()
    fig_operator()
    fig_sequence()
    print("figures written to", OUT)

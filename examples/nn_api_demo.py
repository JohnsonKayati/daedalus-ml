"""Weeks 7-8 Neural Network API demo.

Demonstrates: Sequential, Linear, ReLU, Conv2D, Module.to(),
              cross_entropy, Adam, state_dict save/load.

Run from repo root:
    python examples/nn_api_demo.py
"""
import tempfile
import os
import daedalus
from daedalus.nn import Conv2D, Linear, ReLU, Sequential
from daedalus.optim import Adam

# Device selection.
device = "cuda" if daedalus.cuda_enabled() else "cpu"
print(f"Device: {device}")

# Build a small model.
# Input: [N, 1, 8, 8] grayscale patches → 10 classes
model = Sequential(
    Conv2D(1, 4, kernel_size=3, padding=1),   # [N, 4, 8, 8]
    ReLU(),
    Conv2D(4, 8, kernel_size=3, padding=1),   # [N, 8, 8, 8]
    ReLU(),
)
# Flatten 8*8*8 = 512 and classify (via a separate Linear pass)
clf = Sequential(
    Linear(512, 64),
    ReLU(),
    Linear(64, 10),
)

print(f"\nConv backbone:\n{model}")
print(f"\nClassifier:\n{clf}")

# Move to device.
model.to(device)
clf.to(device)

# Synthetic batch.
batch_size = 4
x = daedalus.full([batch_size, 1, 8, 8], 0.1)
targets = list(range(batch_size))

# Forward pass.
feat = model(x)                          # [4, 8, 8, 8]
print(f"\nFeature map shape: {feat.shape}")

# Flatten spatial dims: [N, 8*8*8] = [N, 512]
feat_flat = feat.reshape([batch_size, 512])
logits = clf(feat_flat)
print(f"Logits shape:      {logits.shape}")

# Cross-entropy loss.
loss = daedalus.cross_entropy(logits, targets)
print(f"Initial loss:      {loss.item():.4f}")

# Backward pass.
loss.backward()

# Adam step.
all_params = list(model.parameters()) + list(clf.parameters())
optimizer = Adam(all_params, lr=0.01)
optimizer.step()

# A few training steps.
print("\nTraining 20 steps with Adam:")
for step in range(20):
    optimizer.zero_grad()
    feat = model(x)
    feat_flat = feat.reshape([batch_size, 512])
    logits = clf(feat_flat)
    loss = daedalus.cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    if step % 5 == 4:
        print(f"  step {step+1:2d}: loss = {loss.item():.4f}")

# Save state dict.
with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
    path = f.name

daedalus.save_state_dict(clf, path)
print(f"\nSaved clf state_dict to {path}")

# Load into a fresh model.
clf2 = Sequential(Linear(512, 64), ReLU(), Linear(64, 10))
daedalus.load_state_dict(clf2, path)
os.unlink(path)

# Verify outputs match
clf.zero_grad()
clf2.zero_grad()
out1 = clf(daedalus.full([1, 512], 0.5)).tolist()
out2 = clf2(daedalus.full([1, 512], 0.5)).tolist()
match = all(abs(a - b) < 1e-5 for a, b in zip(out1, out2))
print(f"save/load roundtrip verified: {match}")

print("\nDone.")

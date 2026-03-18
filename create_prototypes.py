import pickle
import numpy as np

# load embeddings
with open("embeddings.pkl", "rb") as f:
    embeddings = pickle.load(f)

prototypes = {}

# compute prototype (mean embedding per class)
for cls, emb_list in embeddings.items():

    emb_array = np.array(emb_list)

    # mean vector
    prototype = np.mean(emb_array, axis=0)

    prototypes[cls] = prototype

# save prototypes
with open("prototypes.pkl", "wb") as f:
    pickle.dump(prototypes, f)

print("✅ Prototypes created successfully")

# optional debug
for cls in prototypes:
    print(f"Class {cls} → prototype size: {prototypes[cls].shape}")
import streamlit as st
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

st.title("Neural Network Playground")
st.write("Explore hidden layers, neurons, and regularization.")

layers = st.slider("Hidden layers", 1, 3, 1)
neurons = st.slider("Neurons per layer", 2, 64, 8)
alpha = st.slider("L2 regularization (alpha)", 0.0001, 0.1, 0.001, step=0.0001)

X, y = make_moons(noise=0.25, random_state=0, n_samples=600)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)

hidden = tuple([neurons]*layers)
clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=800, random_state=0)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
st.metric("Accuracy", f"{accuracy_score(yte, pred):.3f}")

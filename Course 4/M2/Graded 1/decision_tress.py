import matplotlib
# Use a non-interactive backend to avoid GTK/gi errors in headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def main():
	# 1) Load dataset
	data = load_breast_cancer()
	X = data.data
	y = data.target

	# 2) Train/test split (70:30), stratify, random_state=9001
	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=0.3, random_state=9001, stratify=y
	)

	# 3) Build Decision Tree (max_depth=3, random_state=9001)
	clf = DecisionTreeClassifier(max_depth=3, random_state=9001)
	clf.fit(X_train, y_train)

	# NEW: print root (first) split details
	tree = clf.tree_
	root_idx = 0
	feature_idx = tree.feature[root_idx]
	if feature_idx >= 0:
		feature_name = data.feature_names[feature_idx]
		threshold = tree.threshold[root_idx]
		left = tree.children_left[root_idx]
		right = tree.children_right[root_idx]
		root_samples = tree.n_node_samples[root_idx]
		left_samples = tree.n_node_samples[left]
		right_samples = tree.n_node_samples[right]
		impurity = tree.impurity[root_idx]
		class_counts = [int(x) for x in tree.value[root_idx][0]]
		print(f"\nRoot split -> feature: '{feature_name}' (index {feature_idx}) "
			  f"<= {threshold:.4f}")
		print(f" Root samples: {root_samples}, impurity: {impurity:.4f}, class counts: {class_counts}")
		print(f" Left child samples: {left_samples}, Right child samples: {right_samples}")
	else:
		print("\nThe root node is a leaf (no split).")

	# 4) Predict on test set
	y_pred = clf.predict(X_test)

	# NEW: compute and print accuracy
	acc = accuracy_score(y_test, y_pred)
	print(f"\nTest accuracy: {acc:.4f}")

	# 5) Print confusion matrix and classification report
	cm = confusion_matrix(y_test, y_pred)
	print("Confusion Matrix:")
	print(cm)

	# NEW: number of malignant (true label 0) predicted as benign (predicted label 1)
	# data.target_names[0] == 'malignant', data.target_names[1] == 'benign'
	malignant_as_benign = cm[0, 1]
	print(f"\nNumber of malignant cases predicted as benign: {malignant_as_benign}")

	# NEW: recall for malignant class (true label index 0)
	recall_malignant = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0.0
	print(f"Recall for malignant class: {recall_malignant:.4f}")

	print("\nClassification Report:")
	print(classification_report(y_test, y_pred, target_names=data.target_names))

	# 6) Plot the decision tree and save to file (no GUI required)
	plt.figure(figsize=(14, 8))
	plot_tree(
		clf,
		feature_names=data.feature_names,
		class_names=data.target_names,
		filled=True,
		rounded=True,
		max_depth=3
	)
	plt.title("Decision Tree (max_depth=3)")
	plt.tight_layout()
	output_path = "decision_tree.png"
	plt.savefig(output_path, dpi=150)
	print(f"Decision tree plot saved to: {output_path}")
	# plt.show() removed to avoid GUI backend errors

if __name__ == "__main__":
	main()

# Q6 (theoretical) - concise answer:
# max_depth controls model complexity: smaller depth => higher bias / lower variance;
# larger depth => lower bias / higher variance. Pruning or limiting depth helps reduce overfitting.

# Q7 (theoretical) - concise answer:
# Improve generalization by pruning (cost_complexity_pruning), using parameters like max_depth,
# min_samples_leaf, min_samples_split, using cross-validation, or switching to ensemble methods
# (Random Forests, Gradient Boosting) for better robustness.
import math
import matplotlib.pyplot as plt

# --------------------------------------
# 1. Base de dados
# --------------------------------------
data = [
    ['sunny', 'hot', 'high', False, 'no'],
    ['sunny', 'hot', 'high', True, 'no'],
    ['overcast', 'hot', 'high', False, 'yes'],
    ['rainy', 'mild', 'high', False, 'yes'],
    ['rainy', 'cool', 'normal', False, 'yes'],
    ['rainy', 'cool', 'normal', True, 'no'],
    ['overcast', 'cool', 'normal', True, 'yes'],
    ['sunny', 'mild', 'high', False, 'no'],
    ['sunny', 'cool', 'normal', False, 'yes'],
    ['rainy', 'mild', 'normal', False, 'yes'],
    ['sunny', 'mild', 'normal', True, 'yes'],
    ['overcast', 'mild', 'high', True, 'yes'],
    ['overcast', 'hot', 'normal', False, 'yes'],
    ['rainy', 'mild', 'high', True, 'no']
]
attributes = ['outlook', 'temperature', 'humidity', 'windy']

# --------------------------------------
# 2. Funções auxiliares do ID3
# --------------------------------------
def entropy(examples):
    total = len(examples)
    if total == 0:
        return 0
    positives = sum(1 for e in examples if e[-1] == 'yes')
    negatives = total - positives
    p_pos = positives / total
    p_neg = negatives / total
    ent = 0
    if p_pos > 0:
        ent -= p_pos * math.log2(p_pos)
    if p_neg > 0:
        ent -= p_neg * math.log2(p_neg)
    return ent

def information_gain(examples, attr_index):
    total_entropy = entropy(examples)
    values = set(e[attr_index] for e in examples)
    weighted_entropy = 0
    for v in values:
        subset = [e for e in examples if e[attr_index] == v]
        weighted_entropy += (len(subset) / len(examples)) * entropy(subset)
    return total_entropy - weighted_entropy

def majority_class(examples):
    yes = sum(1 for e in examples if e[-1] == 'yes')
    no = len(examples) - yes
    return 'yes' if yes >= no else 'no'

def id3(examples, attributes):
    classes = [e[-1] for e in examples]

    if classes.count(classes[0]) == len(classes):
        return classes[0]
    if not attributes:
        return majority_class(examples)

    gains = [information_gain(examples, i) for i in range(len(attributes))]
    best_attr_index = gains.index(max(gains))
    best_attr = attributes[best_attr_index]

    tree = {best_attr: {}}
    attr_values = set(e[best_attr_index] for e in examples)

    for value in attr_values:
        subset = [e for e in examples if e[best_attr_index] == value]
        if not subset:
            tree[best_attr][value] = majority_class(examples)
        else:
            remaining_attrs = attributes[:best_attr_index] + attributes[best_attr_index+1:]
            reduced_examples = [e[:best_attr_index] + e[best_attr_index+1:] for e in subset]
            tree[best_attr][value] = id3(reduced_examples, remaining_attrs)
    return tree

# --------------------------------------
# 3. Construir a árvore
# --------------------------------------
decision_tree = id3(data, attributes)

# --------------------------------------
# 4. Visualização com Matplotlib (nós + rótulos estilizados)
# --------------------------------------
def plot_tree(tree, x=0.5, y=1.0, dx=0.25, dy=0.15):
    """Desenha a árvore de decisão recursivamente."""
    if isinstance(tree, dict):
        attr = list(tree.keys())[0]

        # Nó principal (atributo)
        plt.text(
            x, y, attr,
            ha='center', va='center',
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#8ecae6', edgecolor='black', linewidth=1.5)
        )

        children = tree[attr]
        n = len(children)
        for i, (val, subtree) in enumerate(children.items()):
            new_x = x - dx*(n-1)/2 + i*dx
            new_y = y - dy

            # Conecta o nó atual ao próximo
            plt.plot([x, new_x], [y-0.03, new_y+0.05], 'k-', lw=1)

            # Rótulo da escolha (valor do atributo)
            plt.text(
                (x+new_x)/2, (y+new_y)/2 + 0.02, str(val),
                ha='center', va='center', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#bde0fe', edgecolor='black', linewidth=1)
            )

            # Chamada recursiva
            plot_tree(subtree, new_x, new_y, dx/1.5, dy)
    else:
        # Nó folha (decisão final)
        plt.text(
            x, y, tree,
            ha='center', va='center',
            fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#b7e4c7', edgecolor='black', linewidth=1.5)
        )

# --------------------------------------
# 5. Plotar
# --------------------------------------
plt.figure(figsize=(10, 6))
plot_tree(decision_tree)
plt.axis('off')
plt.title("Árvore de Decisão (ID3) com opções destacadas", fontsize=13, weight='bold')
plt.show()

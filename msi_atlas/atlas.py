from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict
import tqdm
import cmapy
import pyro
import torch.nn.functional as F
from pcc import PCUMAP
from torchdr import UMAP
from msi_visual.percentile_ratio import TOP3

class AtlasPlotter:
    def __init__(self, normalized_cm, X, y, label_encoder, extraction_mzs, fontsize=150, yoffset=30, reducer=None, legend=False):
        self.X = X
        self.y = y
        self.label_encoder = label_encoder
        self.extraction_mzs = extraction_mzs
        self.MAX_LOC = 1500
        self.downsample = 10
        self.normalized_cm = normalized_cm
        self.fontsize = fontsize
        self.yoffset = yoffset
        if reducer is not None:
            self.reducer = reducer
        else:
            self.reducer = UMAP(min_dist=0.95, random_state=42)
        self.legend = legend

    def get_figure_as_array(self, fig):
        fig.canvas.draw()
        data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        return data.reshape((h, w, 3))

    def save_figure_as_png(self, fig, filename):
        image = self.get_figure_as_array(fig)
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(filename, image_bgr)

    def get_color_from_index(self, index):
        colors = [
            '#f58231', '#3cb44b', '#f032e6', '#e6194B', '#911eb4',
            '#42d4f4', '#4363d8', '#bfef45', '#fabed4', '#469990',
            '#dcbeff', '#9A6324', '#fffac8', '#800000', '#aaffc3',
            '#808000', '#ffd8b1', '#000075', '#a9a9a9', '#ffffff'
        ]
        return colors[index % len(colors)]

    def get_data_features(self, label):
        indices = np.where(self.y == label)[0]
        return self.X[indices].mean(axis=0)

    def get_nodes(self):
        features = []
        labels = []
        label_names = []
        for label in np.unique(self.y):            
            features.append(self.get_data_features(label))
            labels.append(label)
            label_names.append(self.label_encoder.inverse_transform([label])[0])
        features = np.array(features)
        features_2d = self.reducer.fit_transform(features)
        return features, features_2d, label_names


    def plot_atlas(self, mz=None, filter_categories=None, colorization="data"):
        self.nodes = self.get_nodes()
        features, features_2d, label_names = self.nodes
        features_to_use = features
    
        # Filter names
        names = [name for name in label_names]
        parent_categories = list(set([name.split("_")[0].replace("#", '') for name in names]))
        # for i in range(len(parent_categories)):
        #     if "PLQ" in parent_categories[i]:
        #         parent_categories[i] = "PLQ"


        # Setup category encoding
        category_label_encoder = LabelEncoder()
        parent_category_labels = category_label_encoder.fit_transform(parent_categories)
        parent_category_to_label = dict(zip(parent_categories, parent_category_labels))
        # Scale features
        features_2d_scaled = features_2d.copy()
        for index in [0, 1]:
            features_2d_scaled[:, index] = features_2d_scaled[:, index] - np.percentile(features_2d_scaled[:, index], 1)
            features_2d_scaled[:, index][features_2d_scaled[:, index] < 0.00] = 0.0
            features_2d_scaled[:, index] = features_2d_scaled[:, index] / np.percentile(features_2d_scaled[:, index], 99)
            features_2d_scaled[:, index][features_2d_scaled[:, index] > 1] = 1
            # Scale to [0.1, 0.9] range
            min_val = np.min(features_2d_scaled[:, index])
            max_val = np.max(features_2d_scaled[:, index])
            features_2d_scaled[:, index] = 0.05 + 0.9 * (features_2d_scaled[:, index] - min_val) / (max_val - min_val)
            features_2d_scaled[:, index] = features_2d_scaled[:, index] * self.MAX_LOC
            
        # Find the most top-right node (lowest y, highest x)
        top_right_idx = np.argmin(features_2d_scaled[:, 0])
        features_2d_scaled[top_right_idx, 1] += self.MAX_LOC * 0.06
        top_right_idx = np.argsort(features_2d_scaled[:, 0])[1]
        features_2d_scaled[top_right_idx, 1] += self.MAX_LOC * 0.06
        positions = [(self.MAX_LOC - float(p[0]), self.MAX_LOC - float(p[1])) for p in zip(features_2d_scaled[:, 0], features_2d_scaled[:, 1])]

        if mz is None:
            mz_index = -1
        else:
            if isinstance(mz, list):
                mz_index = [self.extraction_mzs.index(mz_value) for mz_value in mz]
            else:
                mz_index = self.extraction_mzs.index(mz)

        normalized_cm = self.normalized_cm
        # Build graph
        G = nx.Graph(format='png', directed=False)
        for index, name in enumerate(names):
            G.add_node(name, pos=positions[index])

        # Add edges
        edges = []
        edge_confusions = {}
        node_sums = defaultdict(int)
        
        # Setup edge properties
        edge_colors = []
        edge_weight = []
        edge_alpha = []
        color_nodes = []
        if normalized_cm is not None:
            for i in range(len(normalized_cm)):
                for j in range(len(normalized_cm)):
                    if i == j:
                        continue
                    a, b = label_names[i], label_names[j]
                    if normalized_cm[i, j] > 0.01:
                        
                        if a.split("_")[0] == b.split("_")[0]:
                            color = "red"
                        else:
                            color = "green"

                        weight = (normalized_cm[i, j]**2) * 150
 
                        if filter_categories is not None:
                            weight = (normalized_cm[i, j]**2) * 900 #3000
                            found = False
                            if a in filter_categories or b in filter_categories:
                                color_nodes.append(a)
                                color_nodes.append(b)
                                found = True
                            if not found:
                                color = 'lightgray'
                                weight = (normalized_cm[i, j]**2) * 150

                            weight = min(weight, 300)
                        
                        edges.append((a, b))
                        edge_colors.append(color)
                        edge_weight.append(weight)
                        edge_alpha.append(2 * normalized_cm[i, j])
                        #G.add_edge(a, b)
                    node_sums[a] += normalized_cm[i, j]
                    node_sums[b] += normalized_cm[i, j]
                        

        

        # Plot
        layout = dict((n, G.nodes[n]["pos"]) for n in G.nodes())
        fig = plt.figure(figsize=(40*2*3, 32*2*3))

        # Generate background image        
        # if mz_example is None and colorization != "top3":
        if mz is None:
            # white background
            img = np.ones((self.MAX_LOC, self.MAX_LOC, 3), dtype=np.uint8) * 255
        
        else:            
            # landscape background
            if colorization == "data":
                img = np.zeros((self.MAX_LOC//self.downsample, self.MAX_LOC//self.downsample))
            elif colorization == "top3":
                img = np.zeros((self.MAX_LOC//self.downsample, self.MAX_LOC//self.downsample, 3), dtype=np.uint8)
            
            for y in tqdm.tqdm(range(0, self.MAX_LOC, self.downsample)):
                for x in range(0, self.MAX_LOC, self.downsample):
                    data_x = x / self.MAX_LOC
                    data_y = y / self.MAX_LOC
                    
                    d = []
                    for node in G.nodes():
                        node_pos = layout[node]
                        dist = np.sqrt((data_x - node_pos[0]/self.MAX_LOC)**2 + 
                                    (data_y - node_pos[1]/self.MAX_LOC)**2)
                        d.append(dist)
                    
                    weights = np.exp(-np.array(d) * 60)
                    weights = weights / np.sum(weights)
                    if colorization == "data":
                        weighted_features = np.sum(features_to_use * weights[:, None], axis=0)
                        features_at_point = weighted_features[None, :] 
                        features_at_point = features_at_point / np.sum(features_at_point, axis=1)

                        if isinstance(mz_index, list):
                            val = features_at_point[0, mz_index].sum(axis=-1)
                        else:
                            val = features_at_point[0, mz_index]
                    elif colorization == "top3":
                        weighted_features = np.sum(viz * weights[:, None], axis=0)
                        features_at_point = weighted_features[None, :]
                        val = features_at_point
                        

                    img[y//self.downsample, x//self.downsample] = val

            img = cv2.resize(img, (self.MAX_LOC, self.MAX_LOC), interpolation=cv2.INTER_LINEAR)
        
        if img.shape[-1] != 3:
            img_normalized = (img - np.min(img)) / (np.max(img) - np.min(img))
            img_normalized_uint8 = (img_normalized * 255).astype(np.uint8)

            #experimental histogram equalize
            # img_normalized_uint8 = cv2.equalizeHist(img_normalized_uint8)

            img_colored = cv2.applyColorMap(img_normalized_uint8, cmapy.cmap('terrain'))[:, :, ::-1].copy()
        else:
            img_colored = img

        plt.imshow(img_colored[::-1, :, :], zorder=0, interpolation='nearest', 
                    extent=[0, self.MAX_LOC, 0, self.MAX_LOC], aspect='auto')

        plt.tight_layout()
        plt.margins(x=0)
        plt.margins(y=0)

        node_colors = []
        for node in G:
            if "9999PLQ" in node:
                node_name = "PLQ"
            else:
                node_name = node.split("_")[0].replace('#', '')
        
            node_colors.append(self.get_color_from_index(parent_category_to_label[node_name]))

        if filter_categories is not None:
            color_nodes = set(color_nodes)
            for i, node in enumerate(G):
                if node not in color_nodes:
                    node_colors[i] = 'lightgray'

        
        if normalized_cm is not None:
            node_sizes = np.array([node_sums[n] for n in G.nodes()])
            node_sizes = node_sizes / node_sizes.max()
            node_sizes = [(15000//2 + (n) * 100000) for n in node_sizes]
        else:
            node_sizes = np.array([30000 for n in G.nodes()])


        nx.draw_networkx_nodes(G, pos=layout, node_color=node_colors, node_size=node_sizes,
                               edgecolors='black',
                               linewidths=0.5)
        # Draw edges with correct attributes
        nx.draw_networkx_edges(G, pos=layout, edgelist=edges,
                            edge_color=edge_colors, width=edge_weight, arrows=True)


        # Add labels
        for node, pos in layout.items():
            node_header = None
            if "#" in node:
                node_header, node = node.split("#")
            parts = node.split('_')
            name = parts[2] if parts[2] != 'ARTEFACT' else parts[1]
            name = name if name != 'ARTEFACT' else parts[0]
            #plt.text(pos[0]+5, pos[1]-30, f"{node_header} {name}", fontsize=self.fontsize, ha='center', va='bottom')
            if node_header is None:
                plt.text(pos[0]+5, pos[1]-self.yoffset, f"{name}", fontsize=self.fontsize, ha='center', va='bottom')    
            else:
                plt.text(pos[0]+5, pos[1]-self.yoffset, f"{node_header} {name}", fontsize=self.fontsize, ha='center', va='bottom')

        if self.legend:
            # Add legend
            legend_elements = []
            for category in sorted(set(parent_category_to_label.keys())):
                color = self.get_color_from_index(parent_category_to_label[category])
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w',
                                                markerfacecolor=color, markersize=300,
                                                label=f'{category}'))
            
            plt.legend(handles=legend_elements, loc='lower left', fontsize=300)

        if mz is None:
            message = ""
        else:
            if isinstance(mz, list):
                message = "Multiple m/z's"
            else:
                message = f'm/z value: {mz:.4f}'

        message += '                    Explaining the data'
        plt.text(0.01, 0.99, message,
                transform=plt.gca().transAxes, fontsize=300, 
                ha='left', va='top', color='white')
        return plt

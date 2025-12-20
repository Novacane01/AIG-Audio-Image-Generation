import json
from cProfile import label

from PIL import Image
import os
from pathlib import Path
import pandas as pd

class UrbanSquareTemplate:
    template_img_size = (2624,1632)

    def __init__(self, parent_mapping_path:str):
        self.base_dir = Path(__file__).parent.resolve()
        self.data_path = self.base_dir / "urban_square.json"
        self.assets_path = self.base_dir / "assets"
        self.base_template_path = self.assets_path / "urban_square_base.png"

        with open(self.data_path, "r") as f:
            self.data = json.load(f)

        self.label_parent_map = pd.read_csv(parent_mapping_path, index_col=0)

        for entry in self.data:
            entry["image"] = Image.open(os.path.join(self.assets_path, entry["file_name"]))

    # Given a label, return the list of all of its ancestors in the ontology tree
    def get_ancenstors(self, label: str) -> set[str]:
        ancestors = {label}

        # Check if the index exists before accessing it
        if label in self.label_parent_map.index:
            val = self.label_parent_map.loc[label]
            parents = val["parent_mid"]

            if isinstance(parents, pd.Series):
                for p in parents.dropna():
                    ancestors = ancestors.union(self.get_ancenstors(p))
            else:
                if not pd.isna(parents):
                    ancestors.add(parents)

        return ancestors

    # Generate a composite image given a list of assets supported by the environment
    def generate_env(self, labels: list[str] | None = None, out_dir = "out"):
        background = Image.open(self.base_template_path)
        background = background.resize(self.template_img_size) # Resize background to pre-determined size

        if not labels: # If no labels are passed in, generate the complete image
            for entry in sorted(self.data, key=lambda x: x["layer"]):
                image = entry["image"]
                x = entry["coord_x"] - image.width // 2
                y = entry["coord_y"] - image.height // 2
                background.paste(image, (x, y), image)
        else:
            data = {x["id"]: x for x in self.data} # Create a mapping of id to the rest of its data
            valid_template_ids = set(data.keys())  # Get list of ids for this template

            # Find list of labels or an ancestor of the labels that match the ones defined in the template
            found_labels = []
            for label in labels:
                ancestors = self.get_ancenstors(label)
                common_ancestors = list(ancestors & valid_template_ids)
                if common_ancestors:
                    fca = common_ancestors[0] # The more specific the better, so just take the most recent ancestor
                    print(f"Common ancestor ({data[fca]["label"]}) found")
                    found_labels.append(fca)

            # Iterate through the sorted list of labels by their respective layer ordering
            for label in sorted(found_labels, key=lambda l: data[l]["layer"]):
                    label_data = data[label]
                    image = label_data["image"]
                    x = label_data["coord_x"] - image.width // 2
                    y = label_data["coord_y"] - image.height // 2
                    background.paste(image, (x, y), image)

        # Save final image to the destination folder
        try:
            os.makedirs(out_dir, exist_ok=True)
            background.save(os.path.join(out_dir, "env_generated.png"))
        except Exception as e:
            print(e)
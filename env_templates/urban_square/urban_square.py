import json
import math

from PIL import Image
import os
from pathlib import Path
import pandas as pd


def get_image(background, id_data, prob):
    image = id_data["image"].convert("RGBA")
    background = background.convert("RGBA")
    x = id_data["coord_x"] - image.width // 2
    y = id_data["coord_y"] - image.height // 2
    img = image.copy()
    r, g, b, a = img.split()
    a = a.point(lambda p: int(p * math.ceil(prob * 3) / 3))
    img = Image.merge("RGBA", (r, g, b, a))
    overlay = Image.new("RGBA", background.size, (0, 0, 0, 0))
    overlay.paste(img, (x, y))

    return overlay, id_data["layer"]


class UrbanSquareTemplate:
    template_img_size = (2624,1632)

    def __init__(self, parent_mapping_path:str):
        self.base_dir = Path(__file__).parent.resolve()
        self.data_path = self.base_dir / "urban_square.json"
        self.assets_path = self.base_dir / "assets"
        self.base_template_path = self.assets_path / "urban_square_base_2.png"

        with open(self.data_path, "r") as f:
            self.data = json.load(f)

        self.id_parent_map = pd.read_csv(parent_mapping_path, index_col=0)

        self.alternate_map = {}
        for entry in self.data:
            entry["image"] = Image.open(os.path.join(self.assets_path, entry["file_name"]))
            if "variants" in entry:
                for var in entry["variants"]:
                    var["image"] = Image.open(os.path.join(self.assets_path, var["file_name"]))
            if "alternates" in entry:
                for alt in entry["alternates"]:
                    alt["image"] = Image.open(os.path.join(self.assets_path, alt["file_name"]))
                    self.alternate_map[alt["id"]] = entry["id"]

                    if "variants" in entry:
                        alt["variants"] = entry["variants"]
                        alt["variant_id"] = entry["variant_id"]


    # Given an id, return the list of all of its ancestors in the ontology tree
    def get_ancenstors(self, id_: str) -> list[str]:
        ancestors = [id_]

        # Check if the index exists before accessing it
        if id_ in self.id_parent_map.index:
            val = self.id_parent_map.loc[id_]
            parents = val["parent_mid"]

            if isinstance(parents, pd.Series):
                for p in parents.dropna():
                    ancestors += self.get_ancenstors(p)
            else:
                if not pd.isna(parents):
                    ancestors.append(parents)

        return ancestors

    # Generate a composite image given a list of assets supported by the environment
    def generate_env(self, ids: list[str] | None = None, probs: list[float] | None = None, out_path = None, threshold = 0.10):
        if ids is None:
            ids = []
        if probs is None:
            probs = []

        if len(ids) != len(probs):
            raise Exception("Size of ids must equal the size of probabilities")

        background = Image.open(self.base_template_path).convert("RGBA")
        background = background.resize(self.template_img_size) # Resize background to pre-determined size

        if not ids: # If no ids are passed in, generate the complete image
            data = self.data + [var for entry in self.data if "variants" in entry for var in entry["variants"]]
            for entry in sorted(data, key=lambda x: x["layer"]):
                image = entry["image"]
                x = entry["coord_x"] - image.width // 2
                y = entry["coord_y"] - image.height // 2
                background.paste(image, (x, y), image)
        else:
            data = {}
            for x in self.data:
                data[x["id"]] = x
                if "alternates" in x:
                    for alt in x["alternates"]:
                        data[alt["id"]] = alt

            # data = {x["id"]: x for x in self.data} # Create a mapping of id to the rest of its data
            keys, values = data.keys(), data.values()
            valid_template_ids = set(keys) # Get list of ids for this template (including alternate ids)

            # Find list of ids or an ancestor of the ids that match the ones defined in the template
            found_ids = []
            id_probs = []
            for id_, prob in zip(ids, probs):
                if prob < threshold:
                    continue

                ancestors = self.get_ancenstors(id_)
                common_ancestors = [ancestor for ancestor in ancestors if ancestor in valid_template_ids]
                if common_ancestors:
                    fca = common_ancestors[0] # The more specific the better, so just take the most recent ancestor
                    print(f"Common ancestor ({data[fca]["label"]}) found")
                    if fca not in found_ids:
                        found_ids.append(fca)
                        id_probs.append(prob)
                        valid_template_ids.remove(fca)
                        if fca in self.alternate_map:
                            valid_template_ids.remove(self.alternate_map[fca])

                    else:
                        print(f"Common ancestor ({data[fca]["label"]}) already found")

            images = []
            # Iterate through the sorted list of ids by their respective layer ordering
            for id_, prob in zip(found_ids, id_probs):
                id_data = data[id_]
                images.append(get_image(background, id_data, prob))
                if "variants" in id_data:
                    idx = ids.index(id_data["variant_id"])
                    variant_prob = probs[idx]
                    for var in id_data["variants"]:
                        images.append(get_image(background, var, probs[idx]))

                        variant_prob -= 1 / len(id_data["variants"])
                        if variant_prob < 0:
                            break

            for image, _ in sorted(images, key=lambda x: x[1]):
                background = Image.alpha_composite(background, image)

        # Save final image to the destination folder
        if out_path:
            try:
                background.save(out_path)
            except Exception as e:
                print(e)


if __name__ == "__main__":
    ids = [
        "/m/09x0r",
        "/m/04rlf",
        "/m/015p6",
        "/m/0838f",
        "/m/01bjv",
        "/m/06mb1",
        "/m/0k5j",
        "/m/0395lw",
        "/m/0bt9lr",
        "/m/07yv9",
    "/m/03kmc9"
    ]
    import random

    probabilities = [1 for _ in ids]

    template = UrbanSquareTemplate("../../data/audioset_parent_mapping.csv")
    template.generate_env(ids, probabilities)

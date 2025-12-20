import pandas as pd
import requests
import json


def create_parent_mapping(input_csv='data/class_labels_indices.csv', output_csv='data/audioset_parent_mapping.csv'):
    # 1. Download the official AudioSet ontology
    url = "https://raw.githubusercontent.com/audioset/ontology/master/ontology.json"
    print(f"Downloading ontology from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        ontology_data = response.json()
    except Exception as e:
        print(f"Error downloading ontology: {e}")
        return

    # 2. Load your class labels CSV (to ensure we only map what you are interested in)
    try:
        df_labels = pd.read_csv(input_csv)
        # Create a lookup for display names: mid -> display_name
        mid_to_name = pd.Series(df_labels.display_name.values, index=df_labels.mid).to_dict()
        print(f"Loaded {len(df_labels)} labels from {input_csv}")
    except Exception as e:
        print(f"Error reading input CSV: {e}")
        return

    # 3. Build the Child -> Parent mapping
    # The ontology lists children for each node, so we must invert this.
    child_to_parents = {}

    # Initialize all IDs in the map to ensure even root nodes are present
    for item in ontology_data:
        if item['id'] not in child_to_parents:
            child_to_parents[item['id']] = []

        # For every child of this item, record this item as a parent
        for child_id in item['child_ids']:
            if child_id not in child_to_parents:
                child_to_parents[child_id] = []
            child_to_parents[child_id].append(item['id'])

    # 4. Create the output data structure
    # We will create a list of records. If a node has multiple parents,
    # we can either list them in one row or create multiple rows.
    # Creating multiple rows is often easier for filtering "grandparents" later.
    output_rows = []

    for index, row in df_labels.iterrows():
        mid = row['mid']
        display_name = row['display_name']

        parents = child_to_parents.get(mid, [])

        if not parents:
            # This is a root node (e.g., "Human sounds", "Music")
            output_rows.append({
                'mid': mid,
                'display_name': display_name,
                'parent_mid': None,
                'parent_display_name': None
            })
        else:
            for parent_id in parents:
                # Get parent name from our CSV lookup, or from ontology if missing in CSV
                parent_name = mid_to_name.get(parent_id)
                if not parent_name:
                    # Fallback: search in ontology data
                    parent_item = next((x for x in ontology_data if x['id'] == parent_id), None)
                    parent_name = parent_item['name'] if parent_item else "Unknown"

                output_rows.append({
                    'mid': mid,
                    'display_name': display_name,
                    'parent_mid': parent_id,
                    'parent_display_name': parent_name
                })

    # 5. Save to CSV
    result_df = pd.DataFrame(output_rows)
    result_df.to_csv(output_csv, index=False)

    print(f"Success! Mapping saved to {output_csv}")
    print("\nSample Output:")
    print(result_df.head(10))

    # Optional: If you strictly needed a Dictionary for Python use
    # final_dict = result_df.groupby('display_name')['parent_display_name'].apply(list).to_dict()
    # print("\nDictionary Representation (Child -> [Parents]):")
    # print(str(final_dict)[:500] + "...")


if __name__ == "__main__":
    create_parent_mapping()
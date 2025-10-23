import subprocess

import yaml

def update_data_dvc(data_ver):
    # Add data to DVC
    subprocess.run(["dvc", "add", "data"])
    # Add changes to Git
    subprocess.run(["git", "add", "data.dvc"])
    subprocess.run(["git", "commit", "-m", "Create new dataset version"])
    # Create a new Git tag
    tag = "v.",data_ver
    subprocess.run(["git", "tag", "-a", tag, "-m", "Dataset version"])
    # Push changes to the remote repository
    subprocess.run(["git", "push"]) 
    subprocess.run(["dvc", "push"])

if __name__ == "__main__":

    print("updating data version ...")

    with open("config.yaml") as f:
       params = yaml.safe_load(f)
       
    data_ver = params['data'] ['data_version']
    update_data_dvc(data_ver)



from setuptools import setup, find_packages
from typing import List

def parse_requirements(file_name: str)-> List[str]:
    """
    Parse a requirements file and return a list of dependencies.

    Args:
        file_name (str): Path to the requirements file.

    Returns:
        List[str]: A list of package requirements, excluding empty lines and comments.
    """ 
    with open(file_name, "r") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="Telco_Customer_Churn",
    version="0.1.0",
    author="Mohamed Alaadin",
    author_email="Mohamedalaadin01@gmail.com",
    description= "An end-to-end ML project for churn prediction",
    packages= find_packages(),
    install_requires= parse_requirements("requirements.txt")
)
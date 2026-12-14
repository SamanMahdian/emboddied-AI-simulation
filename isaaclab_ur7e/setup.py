from setuptools import find_packages, setup

setup(
    name="ur7e_tasks",
    version="0.1.0",
    description="UR7e + Robotiq 2F-140 beaker tasks for Isaac Lab",
    packages=find_packages(include=["ur7e_tasks"]),
    install_requires=["isaaclab", "isaaclab_rl"],
)

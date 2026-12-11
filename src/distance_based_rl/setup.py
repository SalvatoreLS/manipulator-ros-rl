from setuptools import find_packages, setup

package_name = 'distance_based_rl'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Salvatore Lo Sardo',
    maintainer_email='losardosalvatorejr@gmail.com',
    description='Gymnasium environment and from-scratch SAC agent for distance-based '
                'manipulator control in ROS2 / Gazebo.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'train_agent = distance_based_rl.agent.train:main',
            'train_kinematic = distance_based_rl.agent.train_kinematic:main',
            'eval_agent = distance_based_rl.agent.eval:main',
        ],
    },
)

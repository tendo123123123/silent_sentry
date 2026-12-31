# Experimental Protocol

- ROS 2 Jazzy + Gazebo Harmonic (`thar_desert`, persistent headless server, never restarted).
- Single independent `/clock` bridge per run; genuine asynchronous `sblp_goal_generator` per robot; zero GT in production control; 2.0 m goal tolerance preserved.
- Predeclared whole-map seeds (`region_definition.json`): `W2 (211/307/401)`, `W3 (503/607/709)`, `W4 (809/907/997)`, `W5 (1013/1103/1201)`.

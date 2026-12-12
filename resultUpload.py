import roboflow
# 
rf = roboflow.Roboflow('')

workspace = rf.workspace("npust-sym1f")
project = workspace.project("twroad")
version = project.version(1)



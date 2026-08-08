from topologicpy.Vertex import Vertex
from topologicpy.Edge import Edge
from topologicpy.Wire import Wire
from topologicpy.Face import Face
from topologicpy.Shell import Shell
from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Cluster import Cluster
from topologicpy.Topology import Topology
from topologicpy.Graph import Graph
from topologicpy.Dictionary import Dictionary
from topologicpy.Vector import Vector
from topologicpy.Helper import Helper
from topologicpy.Plotly import Plotly
import numpy as np
import pandas as pd
nan = np.nan
import topologic_core as topologic
import pickle


##########################################################################################################################
############################## Utility functions #########################################################################
##########################################################################################################################

def topo_to_gmsh_format(object_coords_ls):
    
    object_coords_df = pd.DataFrame(object_coords_ls, 
                                columns=['sn_num','X_coord','Y_coord','Z_coord'])

    object_coords_df = object_coords_df.groupby('sn_num')\
        .agg({'X_coord':['min','max'],
            'Y_coord':['min','max'],
            'Z_coord':['min','max']}).reset_index()
    object_coords_df.columns = ['sn_num', 'X_min', 'X_max', 'Y_min', 
                            'Y_max','Z_min','Z_max']

    object_coords_df['length1'] = object_coords_df['X_max'] - object_coords_df['X_min']
    object_coords_df['length2'] = object_coords_df['Y_max'] - object_coords_df['Y_min']
    object_coords_df['length3'] = object_coords_df['Z_max'] - object_coords_df['Z_min']

    return object_coords_df

def get_key(val_, dict_):
    for key,val in dict_.items():
        if val_ == val:
            return key
        elif (val_[1],val_[0]) == val:
            return -key ## same line in reverese direction
        

##########################################################################################################################
############################## Courtroom topology generation #############################################################
##########################################################################################################################

def courtroom(rm_wd,rm_len,rm_ht,exterior_wall_thickness=0.3, gdim=3):
    graph_path = f"courtroom/{gdim}D/graph.brep"
    graph_face_path = f"courtroom/{gdim}D/graph_face.brep"

    ## generate topology 
    room_origin = Vertex.ByCoordinates(0,0,0)
    room = Cell.Prism(origin=room_origin, width=rm_len, length=rm_wd, height=rm_ht, placement="lowerleft")
    dic = Cell.Decompose(room)
    bottom_face = dic['bottomHorizontalFaces'][0]
    bottom_wire = Face.Wire(bottom_face)
    bottom_wire_offset = Wire.ByOffset(bottom_wire, exterior_wall_thickness)
    bottom_thick_face = Face.ByWires(bottom_wire_offset,[bottom_wire])
    normal = Face.Normal(bottom_thick_face)
    if normal[2]<0:
        bottom_thick_face = Face.Invert(bottom_thick_face)
    walls = Cell.ByThickenedFace(bottom_thick_face,rm_ht,bothSides=False)

    if gdim == 2:
        face = Face.Rectangle(origin=room_origin, width=rm_len, length=rm_wd, placement='lowerleft')
        wall_face_vertices = Face.Vertices(face)
        new_face_vertices = []
        for v in wall_face_vertices:
            x = Vertex.X(v)
            y = Vertex.Y(v)
            z = 0
            new_face_vertices.append(Vertex.ByCoordinates([x,y,z]))    
        room = Topology.ReplaceVertices(face,wall_face_vertices,new_face_vertices)
        
    ## convert for gmsh
    wall_vertices_dict = {}
    for i,v in enumerate(Topology.Vertices(room)):
        xyz = "_".join([str(Vertex.X(v)), str(Vertex.Y(v)), str(Vertex.Z(v))])
        wall_vertices_dict[xyz] = i+1

    connected_vertices = {}
    for i,edge in enumerate(Topology.Edges(room)):
        
        vertices = ["_".join([str(Vertex.X(v)), str(Vertex.Y(v)), str(Vertex.Z(v))]) 
                    for v in Topology.Vertices(edge)]
        
        connected_vertices[i+1]= (wall_vertices_dict[vertices[0]],wall_vertices_dict[vertices[1]])

    face_edges = {}
    if gdim == 3:
        search_word = 'Face'
    else:
        search_word = 'bottomHorizontalFaces'
    j = 1
    for key,val in dic.items():
        if key.find(search_word)>=0:
            for face in val:
                face_vertices = [wall_vertices_dict["_".join([str(Vertex.X(v)), str(Vertex.Y(v)), str(Vertex.Z(v))])] 
                                for v in Topology.Vertices(face)]
                face_edges[j] = [get_key((v,face_vertices[k+1]),connected_vertices) 
                                if k<len(face_vertices)-1 
                                else get_key((v,face_vertices[0]),connected_vertices)
                                for k,v in enumerate(face_vertices)]
                j+=1

    face = Face.Rectangle(origin=room_origin, width=rm_len, length=rm_wd, placement='lowerleft')
    # Topology.ExportToBREP(naviagtion_graph_from_face(face), path=graph_path, overwrite=True)
    Topology.ExportToBREP(face, path=graph_face_path, overwrite=True)
    
    pickle.dump({"wall_vertices_dict":wall_vertices_dict,"connected_vertices":connected_vertices,"face_edges":face_edges},
                open(f"courtroom/{gdim}D/topology.pkl","wb"))

    
##########################################################################################################################
############################## Carehome topology generation ##############################################################
##########################################################################################################################

def carehome(rm_wd,rm_len,rm_ht,gdim=3,exterior_wall_thickness = 0.3,interior_wall_thickness = 0.1):
    graph_path = f"carehome/{gdim}D/graph.brep" 
    graph_face_path = f"carehome/{gdim}D/graph_face.brep" 
    br_param_dict = {"br1":[(-12,-5,0), 3,5,3], "br2":[(-9,-5,0), 3,5,3], "br3":[(-6,-5,0), 6,5,3], "br4":[(-4,-9,0), 4,4,3], "br5":[(-4,-13,0), 4,4,3],
                     "cr1":[(-10,-13,0), 4,6,3], "cr2":[(-14,-13,0), 4,6,3]
                     }
    br_dict = {}
    for key, val in br_param_dict.items():
        origin = Vertex.ByCoordinates(*val[0])
        br = Cell.Prism(origin=origin, width=val[1], length=val[2], height=val[3], placement="lowerleft")
        br_dict[key] = br
    
    corridor_vertices = [Vertex.ByCoordinates(-14, -7, 0), Vertex.ByCoordinates(-14, 0, 0), Vertex.ByCoordinates(-12, 0, 0), Vertex.ByCoordinates(-12, -5, 0), Vertex.ByCoordinates(-4, -5, 0), Vertex.ByCoordinates(-4, -13, 0), Vertex.ByCoordinates(-6, -13, 0), Vertex.ByCoordinates(-6, -7, 0)]
    corridor_face = Face.ByVertices(corridor_vertices)
    corridor = Cell.ByThickenedFace(face=corridor_face, bothSides=False, reverse=True, thickness=3)

    rooms = [br_dict[key] for key in br_dict.keys()] + [corridor]
    house = CellComplex.ByCells(rooms)

    dic = CellComplex.Decompose(house)
    outer_vertex_coords = []
    for face in dic['externalVerticalFaces']:
        for vertex in Face.Vertices(face):
            outer_vertex_coords.append([Vertex.X(vertex), Vertex.Y(vertex)])

    room_start_coords = list(pd.DataFrame(outer_vertex_coords,
                                        columns=['X_coord','Y_coord'])\
                                        .sort_values(by=['X_coord','Y_coord'])\
                                        .drop_duplicates().iloc[0])
    
    dic = CellComplex.Decompose(house)
    ivf = dic['internalVerticalFaces']
    inner_vertex_coords = []
    for i,face in enumerate(ivf):
        for vertex in Face.Vertices(face):
            inner_vertex_coords.append([i,Vertex.X(vertex), Vertex.Y(vertex),0])

    walls_coords_df = topo_to_gmsh_format(inner_vertex_coords)
    
    # Doors
    door_param_dict = {"d1":[(-10.5,-5,0.05), 1,2.1,"lowerleft", [1,0,0], 90], "d2":[(-7.5,-5,0.05), 1,2.1,"lowerleft", [1,0,0], 90], 
                       "d3":[(-5.5,-5,0.05), 1,2.1,"lowerleft", [1,0,0], 90], "d4":[(-4,-8.5,0.05), 2.1,1,"lowerleft", [0,1,0], -90], 
                       "d5":[(-4,-12.5,0.05), 2.1,1,"lowerleft", [0,1,0], -90], "d6":[(-6,-12.5,0.05), 2.1,1,"lowerleft", [0,1,0], -90],
                       "d7":[(-13.5,-7,0.05), 1,2.1,"lowerleft", [1,0,0], 90]
                       }
    door_dict = {}
    for key, val in door_param_dict.items():
        orig = Vertex.ByCoordinates(*val[0])
        d = Face.Rectangle(origin=orig, width=val[1], length=val[2], placement=val[3])
        d = Topology.Rotate(d, origin=orig, axis = val[4], angle=val[5])
        door_dict[key] = d

    doors = list(door_dict.values())
    house = Topology.AddApertures(house, doors, exclusive=True, subTopologyType="face", tolerance=0.001)
    
    doors_coords = []
    for i, dr in enumerate(doors):
        for vertex in Face.Vertices(dr):
            doors_coords.append([i,Vertex.X(vertex), Vertex.Y(vertex), Vertex.Z(vertex)])
    doors_coords_df = topo_to_gmsh_format(doors_coords)

    interior_wall_thickness = 0.1
    dic = CellComplex.Decompose(house)
    ivf = dic['internalVerticalFaces']
    ivf = [Cell.ByThickenedFace(x, interior_wall_thickness, tolerance=0.01) for x in ivf]
    interior_walls = ivf[0]
    for wall in ivf[1:]:
        interior_walls = Topology.Union(interior_walls, wall)
    cells = Topology.Cells(interior_walls)
    interior_walls = [Cell.ByFaces(Topology.Faces(Topology.RemoveCoplanarFaces(cell)), tolerance=0.0001, ) for cell in cells]
    
    cutters = [Cell.ByThickenedFace(f, thickness=0.3) for f in doors]
    cluster = Cluster.ByTopologies(cutters)
    interior_walls02 = Topology.Difference(Cluster.ByTopologies(interior_walls), cluster)

    bhf = dic['bottomHorizontalFaces']
    shell = Shell.ByFaces(bhf)
    horiz_slab = Face.ByShell(shell)
    wire = Wire.RemoveCollinearEdges(Face.Wire(horiz_slab), angTolerance=2)
    ext_offset = Wire.ByOffset(wire, offset=exterior_wall_thickness)
    face = Face.ByWires(ext_offset, [wire])
    normal = Face.Normal(face)
    if normal[2] < 0:
        face = Face.Invert(face)
    normal = Edge.ByFaceNormal(face)
    exterior_walls02 = Cell.ByThickenedFace(face, thickness=3, bothSides=False, tolerance=0.001)
    interior_walls03 = Topology.Difference(interior_walls02, exterior_walls02)
    all_walls = Topology.Union(exterior_walls02, interior_walls03)

    furniture_param_dict = {"bed1":[(-11.3,-1.1,0), 1.2,2,0.6,"bottom"], "desk1":[(-9.5,-2.5,0), 0.7,1.5,0.6,"bottom"], "ch1":[(-10.2,-2.5,0), 0.5,0.5,0.6,"bottom"],
                            "bed2":[(-8.3,-1.1,0), 1.2,2,0.6,"bottom"], "desk2":[(-6.5,-2.5,0), 0.7,1.5,0.6,"bottom"],"ch2":[(-7.2,-2.5,0), 0.5,0.5,0.6,"bottom"],
                            "bed3_1":[(-5.3,-1.1,0), 1.2,2,0.6,"bottom"], "desk3_1":[(-3,-0.5,0), 1.5,0.7,0.6,"bottom"], "ch3_1":[(-3,-1.3,0), 0.5,0.5,0.6,"bottom"],
                            "bed3_2":[(-0.7,-1.1,0), 1.2,2,0.6,"bottom"], "desk3_2":[(-1,-4.55,0), 1.5,0.7,0.6,"bottom"], "ch3_2":[(-1,-3.65,0), 0.5,0.5,0.6,"bottom"],
                            "bed4":[(-1.1,-5.7,0), 2,1.2,0.6,"bottom"], "desk4":[(-1,-8.55,0), 1.5,0.7,0.6,"bottom"], "ch4":[(-1,-7.65,0), 0.5,0.5,0.6,"bottom"],
                            "bed5":[(-1.1,-9.7,0), 2,1.2,0.6,"bottom"], "desk5":[(-1,-12.55,0), 1.5,0.7,0.6,"bottom"], "ch5":[(-1,-11.65,0), 0.5,0.5,0.6,"bottom"],
                            "cr_table":[(-12,-11,0), 1,1,0.6,"bottom"], "cr_ch1":[(-12,-10,0), 0.5,0.5,0.6,"bottom"], "cr_ch2":[(-12,-12,0), 0.5,0.5,0.6,"bottom"],
                            "cr_ch3":[(-11,-11,0), 0.5,0.5,0.6,"bottom"], "cr_ch4":[(-13,-11,0), 0.5,0.5,0.6,"bottom"], "cr_tv":[(-6.5,-9.5,0), 0.7,1.8,0.6,"bottom"], 
                            "cr_sofa1":[(-8.5,-7.7,0), 1.5,0.8,0.6,"bottom"],"cr_sofa2":[(-9.5,-9.5,0), 0.7,2,0.6,"bottom"],"cr_sofa3":[(-8.5,-11.3,0), 1.6,0.7,0.6,"bottom"]}

    furniture_dict = {}
    for key, val in furniture_param_dict.items():
        origin = Vertex.ByCoordinates(*val[0])
        furniture = Cell.Prism(origin=origin, width=val[1], length=val[2], height=val[3], placement=val[4])
        furniture_dict[key] = furniture

    furniture = list(furniture_dict.values())
    furn_cluster = Cluster.ByTopologies(furniture)
    doors_cluster = Cluster.ByTopologies(doors)

    furniture_coords = []
    for i, fur in enumerate(furniture):
        for vertex in Cell.Vertices(fur):
            furniture_coords.append([i,Vertex.X(vertex), Vertex.Y(vertex), Vertex.Z(vertex)])

    furniture_coords_df = topo_to_gmsh_format(furniture_coords)

    height = 0.3
    wall_vertices = Topology.Vertices(all_walls)
    wall_vertices_x = [Vertex.X(i) for i in wall_vertices]
    wall_vertices_y = [Vertex.Y(i) for i in wall_vertices]
    x_centre = (max(wall_vertices_x)+min(wall_vertices_x))/2
    y_centre = (max(wall_vertices_y)+min(wall_vertices_y))/2
    width = max(wall_vertices_x)-min(wall_vertices_x)
    length = max(wall_vertices_y)-min(wall_vertices_y)
    # create the face bounded by walls
    rect = Face.Rectangle(Vertex.ByCoordinates(x_centre,y_centre,height), width=width+2, length=length+2)
    ob = Face.Wire(rect) #Outer boundary
    floorplan = Topology.SelfMerge(Topology.Difference(rect, all_walls))
    furniture_face = Topology.Difference(rect, furn_cluster)
    furniture_vertices = Topology.Vertices(furniture_face)
    floorplan_furniture = Topology.SelfMerge(Topology.Difference(floorplan, furn_cluster))
    faces = Topology.Faces(floorplan_furniture)
    final_face = faces[1]

    # Topology.ExportToBREP(naviagtion_graph_from_face(final_face), path=graph_path, overwrite=True)
    Topology.ExportToBREP(final_face, path=graph_face_path, overwrite=True)

    pickle.dump({"room_start_coords":room_start_coords,"walls_coords":walls_coords_df,
                 "doors_coords_df":doors_coords_df,"furniture_coords_df":furniture_coords_df},
                open(f"carehome/{gdim}D/topology.pkl","wb"))
    

##########################################################################################################################
############################## Supermarket topology generation ###########################################################
##########################################################################################################################
def supermarket(rm_wd,rm_len,rm_ht,gdim=3,exterior_wall_thickness = 0.3,interior_wall_thickness = 0.1):
    graph_path = f"supermarket/{gdim}D/graph.brep" 
    items_path = f"supermarket/{gdim}D/items.brep"
    graph_face_path = f"supermarket/{gdim}D/graph_face.brep" 

    room_origin = Vertex.ByCoordinates(0,0,0)
    room = Cell.Prism(origin=room_origin, width=14, length=14, height=3, placement="bottom")

    rooms = [room]
    house = CellComplex.ByCells(rooms)

    dic = CellComplex.Decompose(house)
    outer_vertex_coords = []
    for face in dic['externalVerticalFaces']:
        for vertex in Face.Vertices(face):
            outer_vertex_coords.append([Vertex.X(vertex), Vertex.Y(vertex)])


    room_start_coords = list(pd.DataFrame(outer_vertex_coords,
                                        columns=['X_coord','Y_coord'])\
                                        .sort_values(by=['X_coord','Y_coord'])\
                                        .drop_duplicates().iloc[0])
    
    orig = Vertex.ByCoordinates(0,-7,1.05)
    d1 = Face.Rectangle(origin=orig, width=2, length=2.1, placement="center")
    d1 = Topology.Rotate(d1, origin=orig, axis = [1,0,0], angle=90)

    doors = [d1]
    house = Topology.AddApertures(house, doors, exclusive=True, subTopologyType="face", tolerance=0.001)

    doors_coords = []
    for i, dr in enumerate(doors):
        for vertex in Face.Vertices(dr):
            doors_coords.append([i,Vertex.X(vertex), Vertex.Y(vertex), Vertex.Z(vertex)])

    doors_coords_df = topo_to_gmsh_format(doors_coords)

    dic = CellComplex.Decompose(house)
    bhf = dic['bottomHorizontalFaces']
    shell = Shell.ByFaces(bhf)
    horiz_slab = Face.ByShell(shell)
    wire = Wire.RemoveCollinearEdges(Face.Wire(horiz_slab), angTolerance=2)
    ext_offset = Wire.ByOffset(wire, offset=exterior_wall_thickness)
    face = Face.ByWires(ext_offset, [wire])
    normal = Face.Normal(face)
    if normal[2] < 0:
        face = Face.Invert(face)
    normal = Edge.ByFaceNormal(face)
    exterior_walls02 = Cell.ByThickenedFace(face, thickness=3, bothSides=False, tolerance=0.001)
    cutters = [Cell.ByThickenedFace(f, thickness=0.6) for f in doors]
    cluster = Cluster.ByTopologies(cutters)
    all_walls = Topology.Difference(Cluster.ByTopologies(exterior_walls02), cluster)

    furniture_param_dict = {"basket":[(1.5,-6.2,0), 0.8,0.8,0.6,"bottom"], "shelve1":[(6.4,0,0), 1.2,8,2,"bottom"], "shelve2":[(3.4,0,0), 1.2,8,2,"bottom"],
                            "shelve3":[(0.4,0,0), 1.2,8,2,"bottom"], "shelve4":[(-2.6,1,0), 1.2,6,2,"bottom"], "shelve5":[(0.9,6.4,0), 11,1.2,2,"bottom"],
                            "shelve6":[(4.8,-6.4,0), 4,1.2,2,"bottom"], "self1":[(-6.6,4,0), 0.8,0.8,1.6,"bottom"], "self2":[(-6.6,1.5,0), 0.8,0.8,1.6,"bottom"],
                            "self3":[(-6.6,-1,0), 0.8,0.8,1.6,"bottom"], 
                            # "self4":[(-6.6,-3.5,0), 0.8,0.8,1.6,"bottom"], ### extra checkout counter
                            "counter":[(-5,-5.8,0), 0.8,2.4,1,"bottom"]}
    furniture_dict = {}
    for key, val in furniture_param_dict.items():
        origin = Vertex.ByCoordinates(*val[0])
        furniture = Cell.Prism(origin=origin, width=val[1], length=val[2], height=val[3], placement=val[4])
        furniture_dict[key] = furniture

    furniture = list(furniture_dict.values())
    furn_cluster = Cluster.ByTopologies(furniture)
    doors_cluster = Cluster.ByTopologies(doors)
    shelves_cluster = Cluster.ByTopologies([furniture_dict[key] for key in furniture_dict.keys() if key.find("shelve")>=0])

    furniture_coords = []
    for i, fur in enumerate(furniture):
        for vertex in Cell.Vertices(fur):
            furniture_coords.append([i,Vertex.X(vertex), Vertex.Y(vertex), Vertex.Z(vertex)])

    furniture_coords_df = topo_to_gmsh_format(furniture_coords)

    # Create large rectangle as cutting plane
    height = 0.3
    wall_vertices = Topology.Vertices(all_walls)
    wall_vertices_x = [Vertex.X(i) for i in wall_vertices]
    wall_vertices_y = [Vertex.Y(i) for i in wall_vertices]
    x_centre = (max(wall_vertices_x)+min(wall_vertices_x))/2
    y_centre = (max(wall_vertices_y)+min(wall_vertices_y))/2
    width = max(wall_vertices_x)-min(wall_vertices_x)
    length = max(wall_vertices_y)-min(wall_vertices_y)
    # create the face bounded by walls
    rect = Face.Rectangle(Vertex.ByCoordinates(x_centre,y_centre,height), width=width+2, length=length+2)
    floorplan = Topology.SelfMerge(Topology.Difference(rect, all_walls))
    furniture_face = Topology.SelfMerge(Topology.Difference(rect, furn_cluster))
    furniture_vertices = Topology.Vertices(furniture_face)
    floorplan_furniture = Topology.SelfMerge(Topology.Difference(floorplan, Cluster.ByTopologies([furn_cluster,doors_cluster])))
    faces = Topology.Faces(floorplan_furniture)
    final_face = faces[1]

    # Topology.ExportToBREP(naviagtion_graph_from_face(final_face), path=graph_path, overwrite=True)
    Topology.ExportToBREP(final_face, path=graph_face_path, overwrite=True)

    viewpoints = []
    furniture_faces = [furniture_face]
    exterior = Cluster.ByTopologies(Face.Wires(final_face),silent=True)
    for face in furniture_faces:
        if Face.Area(face)>2:
            edges = Face.Edges(face)
            for edge in edges:
                if Edge.Length(edge)>2:
                    for i in range(5):
                        vertex = Edge.VertexByParameter(edge,i/5)
                        if Vertex.IsInternal(vertex,exterior):
                            viewpoints.append(vertex)
                else:
                    for i in range(2):
                        vertex = Edge.VertexByParameter(edge,i/2)
                        if Vertex.IsInternal(vertex,exterior):
                            viewpoints.append(vertex)

    items = Topology.Translate(Cluster.ByTopologies(viewpoints,silent=True),z=-height, silent=True)
    
    Topology.ExportToBREP(Cluster.ByTopologies(items,silent=True), items_path, overwrite=True)
    
    pickle.dump({"room_start_coords":room_start_coords,"doors_coords_df":doors_coords_df,"furniture_coords_df":furniture_coords_df},
                open(f"supermarket/{gdim}D/topology.pkl","wb"))
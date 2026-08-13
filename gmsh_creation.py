import gmsh
import pickle
from mpi4py import MPI
import dolfinx.io.gmsh as gmshio
from dolfinx.io import XDMFFile
import adios4dolfinx

def courtroom_mesh(L,W,H,scenario="courtroom",mesh_size=0.2,gdim=2):
    topology_output = pickle.load(open(f'courtroom/{gdim}D/topology.pkl', 'rb'))
    wall_vertices_dict = topology_output['wall_vertices_dict']
    connected_vertices = topology_output['connected_vertices']
    face_edges = topology_output['face_edges']
    
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    
    for v,i in wall_vertices_dict.items():    
        gmsh.model.geo.addPoint(float(v.split("_")[0]),float(v.split("_")[1])
                                    ,float(v.split("_")[2]), mesh_size, i)
    
        
    for i,(v1,v2) in connected_vertices.items():
        gmsh.model.geo.addLine(v1,v2,i)

    for i,(e1,e2,e3,e4) in face_edges.items():
        gmsh.model.geo.addCurveLoop([e1,e2,e3,e4],i)

    for i in range(len(face_edges.keys())):
        gmsh.model.geo.addPlaneSurface([i+1],i+1)

    
    if gdim == 3:
        gmsh.model.geo.addSurfaceLoop(list(face_edges.keys()),1)
        gmsh.model.geo.addVolume([1],1)

    gmsh.model.geo.synchronize()
    
    surfaces = [s[1] for s in gmsh.model.getEntities(2)]
    gmsh.model.addPhysicalGroup(2, surfaces, 2)
    gmsh.model.setPhysicalName(2, 2, "Cuboid Surfaces")

    lines = [s[1] for s in gmsh.model.getEntities(1)]
    gmsh.model.addPhysicalGroup(1, lines, 3)
    gmsh.model.setPhysicalName(1, 3, "Cuboid walls")

    if gdim == 3:
        gmsh.model.addPhysicalGroup(3, [1], 1)
        gmsh.model.setPhysicalName(3, 1, "Cuboid Volume")

    gmsh.model.mesh.generate(gdim)       
    gmsh_model_rank = 0
    mesh_comm = MPI.COMM_WORLD
    output = gmshio.model_to_mesh(gmsh.model, mesh_comm, gmsh_model_rank, gdim=gdim)
    domain, cell_markers, facet_markers = output.mesh, output.cell_tags, output.facet_tags
    gmsh.finalize()  

    cell_markers.name = "cell_markers"
    facet_markers.name = "facet_markers"

    # with XDMFFile(domain.comm, f"courtroom/{gdim}D/mesh.xdmf", "w") as xdmf:
    #     xdmf.write_mesh(domain)
    #     if cell_markers is not None:
    #         xdmf.write_meshtags(cell_markers, domain.geometry)
    #     if facet_markers is not None:
    #         xdmf.write_meshtags(facet_markers, domain.geometry)

    adios4dolfinx.write_mesh(
    filename=f"courtroom/{gdim}D/mesh.bp",
    mesh=domain,
    engine="BPFile",
    )

    adios4dolfinx.write_meshtags(
        filename=f"courtroom/{gdim}D/mesh.bp",
        mesh = domain,
        meshtags=cell_markers,
        engine="BPFile",
    )

    adios4dolfinx.write_meshtags(
        filename=f"courtroom/{gdim}D/mesh.bp",
        mesh = domain,
        meshtags=facet_markers,
        engine="BPFile",
    )


    return domain,facet_markers
    
def carehome_supermarket_3Dmesh( L, W, H ,scenario = "carehome", t = 0.1, mesh_size=0.2,gdim=3):

    topology_output = pickle.load(open(f'{scenario}/{gdim}D/topology.pkl', 'rb'))
    
    room_start_coords = topology_output['room_start_coords']
    if scenario == "carehome":
        walls_coords = topology_output['walls_coords']
    doors_coords_df = topology_output['doors_coords_df']
    furniture_coords_df = topology_output['furniture_coords_df']


    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("room_with_walls_and_holes")

  
    # 1. Outer room
    room = gmsh.model.occ.addBox(room_start_coords[0],room_start_coords[1]
                                , 0, L, W, H)


    # 2. Internal walls 
    if scenario == "carehome":
        walls = []
        for index, row in walls_coords.iterrows():

            if row['length1'] == 0:
                tag = gmsh.model.occ.addBox(row['X_min'],row['Y_min'],0,t,row['length2'],H)
            else :
                tag = gmsh.model.occ.addBox(row['X_min'],row['Y_min'],0,row['length1'],t,H)

            walls.append(tag)

        wall_entities = [(3, wall) for wall in walls]

    # # 3. cut out for doors
    doors = []
    for index, row in doors_coords_df.iterrows():
        if row['length1'] == 0:
            door = gmsh.model.occ.addBox(row['X_min'],row['Y_min'],row['Z_min'],
                                        t,row['length2'],row['length3'])
        elif row['length2'] == 0:
            door = gmsh.model.occ.addBox(row['X_min'],row['Y_min'],row['Z_min'],
                                        row['length1'],t,row['length3'])
        else:
            door = gmsh.model.occ.addBox(row['X_min'],row['Y_min'],row['Z_min'],
                                        row['length1'],row['length2'],t)
        doors.append(door)

    door_entities = [(3, door) for door in doors]

    # # 3. Furniture/holes (cutouts)
    furnitures = []
    for index, row in furniture_coords_df.iterrows():
        fur = gmsh.model.occ.addBox(row['X_min'],row['Y_min'],row['Z_min'],
                                        row['length1'],row['length2'],row['length3'])
        
        furnitures.append(fur)

    furniture_entities = [(3, fur) for fur in furnitures]

    # 4. Subtract door from wall → perforated wall
    if scenario == "carehome":
        cut_wall_entities, _ = gmsh.model.occ.cut(wall_entities, door_entities, removeObject=True, removeTool=True)

        # 4. Partition room by walls
        volumes, _ = gmsh.model.occ.fragment([(3, room)], cut_wall_entities, removeObject=True, removeTool=True)

    else:
        volumes, _ = gmsh.model.occ.fragment([(3, room)], door_entities, removeObject=True, removeTool=True)

    # # 5. Cut out doors and furnitures
    final_volumes, _ = gmsh.model.occ.cut(volumes,  furniture_entities)

    if scenario == "carehome":
        ## removing walls 
        gmsh.model.occ.remove(cut_wall_entities, recursive=True)

    final_volumes_without_walls = gmsh.model.occ.getEntities(3)

    gmsh.model.occ.synchronize()

    # 6. Physical groups
    # All remaining sub-volumes (subdomains)
    subdomain_tags = [v[1] for v in final_volumes_without_walls if v[0] == 3]
    gmsh.model.addPhysicalGroup(3, subdomain_tags, 1)
    gmsh.model.setPhysicalName(3, 1, "Subdomains")

    # # All surfaces
    surface_tags = [s[1] for s in gmsh.model.getEntities(2)]
    gmsh.model.addPhysicalGroup(2, surface_tags, 2)
    gmsh.model.setPhysicalName(2, 2, "Boundaries")

    ## all lines
    lines = [s[1] for s in gmsh.model.getEntities(1)]
    gmsh.model.addPhysicalGroup(1, lines, 3)
    gmsh.model.setPhysicalName(1, 3, "Cuboid walls")

    # # 7. Mesh generation
    gmsh.option.setNumber("Mesh.MeshSizeFactor", mesh_size)
    gmsh.model.mesh.generate(gdim)
    

    # # 8. Convert to Dolfinx mesh
    mesh_comm = MPI.COMM_WORLD
    output = gmshio.model_to_mesh(
        gmsh.model, mesh_comm, 0, gdim=gdim
    )
    domain, cell_markers, facet_markers = output.mesh, output.cell_tags, output.facet_tags

    gmsh.finalize()

    # with XDMFFile(domain.comm, f"{scenario}/{gdim}D/mesh.xdmf", "w") as xdmf:
    #     xdmf.write_mesh(domain)
    cell_markers.name = "cell_markers"
    facet_markers.name = "facet_markers"

    
    adios4dolfinx.write_mesh(
    filename=f"{scenario}/{gdim}D/mesh.bp",
    mesh=domain,
    engine="BPFile",
    )

    adios4dolfinx.write_meshtags(
        filename=f"{scenario}/{gdim}D/mesh.bp",
        mesh = domain,
        meshtags=cell_markers,
        engine="BPFile",
    )

    adios4dolfinx.write_meshtags(
        filename=f"{scenario}/{gdim}D/mesh.bp",
        mesh = domain,
        meshtags=facet_markers,
        engine="BPFile",
    )
    
    num_cells = domain.topology.index_map(domain.topology.dim).size_global
    print(f"Mesh saved successfully with {num_cells} cells for {scenario} {gdim}D.")

    return domain,facet_markers

def carehome_supermarket_2Dmesh( L, W, H ,scenario = "carehome", t = 0.1, mesh_size=0.2,gdim=2):

    topology_output = pickle.load(open(f'{scenario}/{gdim}D/topology.pkl', 'rb'))
    
    room_start_coords = topology_output['room_start_coords']
    if scenario == "carehome":
        walls_coords = topology_output['walls_coords']
    doors_coords_df = topology_output['doors_coords_df']
    furniture_coords_df = topology_output['furniture_coords_df']
    
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("room_with_walls_and_holes")


        # 1. Outer room
    room = gmsh.model.occ.addRectangle(room_start_coords[0],room_start_coords[1],0
                                        ,L, W)


    # 2. Internal walls 
    if scenario == "carehome":
        walls = []
        for index, row in walls_coords.iterrows():

            if row['length1'] == 0:
                tag = gmsh.model.occ.addRectangle(row['X_min'],row['Y_min'],0,t,row['length2'])
            else :
                tag = gmsh.model.occ.addRectangle(row['X_min'],row['Y_min'],0,row['length1'],t)

            walls.append(tag)

        wall_entities = [(2, wall) for wall in walls]


    # # 3. cut out for doors
    doors = []
    for index, row in doors_coords_df.iterrows():
        if row['length1'] == 0:
            door = gmsh.model.occ.addRectangle(row['X_min'],row['Y_min'],0,
                                        t,row['length2'])
        elif row['length2'] == 0:
            door = gmsh.model.occ.addRectangle(row['X_min'],row['Y_min'],0,
                                        row['length1'],t)
        else:
            door = gmsh.model.occ.addRectangle(row['X_min'],row['Y_min'],0,
                                        row['length1'],row['length2'])
        doors.append(door)

    door_entities = [(2, door) for door in doors]
    
    # # 3. Furniture/holes (cutouts)
    furnitures = []
    for index, row in furniture_coords_df.iterrows():
        fur = gmsh.model.occ.addRectangle(row['X_min'],row['Y_min'],0,
                                        row['length1'],row['length2'])
        
        furnitures.append(fur)

    furniture_entities = [(2, fur) for fur in furnitures]

    # 4. Subtract door from wall → perforated wall
    if scenario == "carehome":
        cut_wall_entities, _ = gmsh.model.occ.cut(wall_entities, door_entities, removeObject=True, removeTool=True)

        # 4. Partition room by walls
        volumes, _ = gmsh.model.occ.fragment([(2, room)], cut_wall_entities, removeObject=True, removeTool=True)

    else:
        volumes, _ = gmsh.model.occ.fragment([(2, room)], door_entities, removeObject=True, removeTool=True)

    # # 5. Cut out doors and furnitures
    final_volumes, _ = gmsh.model.occ.cut(volumes,  furniture_entities)

    if scenario == "carehome":
        ## removing walls 
        gmsh.model.occ.remove(cut_wall_entities, recursive=True)


    gmsh.model.occ.synchronize()

    # # All surfaces
    surface_tags = [s[1] for s in gmsh.model.getEntities(2)]
    gmsh.model.addPhysicalGroup(2, surface_tags, 2)
    gmsh.model.setPhysicalName(2, 2, "Boundaries")

    ## lines
    lines = [s[1] for s in gmsh.model.getEntities(1)]
    gmsh.model.addPhysicalGroup(1, lines, 3)
    gmsh.model.setPhysicalName(1, 3, "Cuboid walls")

    # # 7. Mesh generation
    gmsh.option.setNumber("Mesh.MeshSizeFactor", mesh_size)
    gmsh.model.mesh.generate(gdim)


    # # 8. Convert to Dolfinx mesh
    mesh_comm = MPI.COMM_WORLD
    output = gmshio.model_to_mesh(
        gmsh.model, mesh_comm, 0, gdim=gdim
    )
    domain, cell_markers, facet_markers = output.mesh, output.cell_tags, output.facet_tags
    gmsh.finalize()

    # with XDMFFile(domain.comm, f"{scenario}/{gdim}D/mesh.xdmf", "w") as xdmf:
    #     xdmf.write_mesh(domain)

    cell_markers.name = "cell_markers"
    facet_markers.name = "facet_markers"

    
    adios4dolfinx.write_mesh(
    filename=f"{scenario}/{gdim}D/mesh.bp",
    mesh=domain,
    engine="BPFile",
    )

    adios4dolfinx.write_meshtags(
        filename=f"{scenario}/{gdim}D/mesh.bp",
        mesh = domain,
        meshtags=cell_markers,
        engine="BPFile",
    )

    adios4dolfinx.write_meshtags(
        filename=f"{scenario}/{gdim}D/mesh.bp",
        mesh = domain,
        meshtags=facet_markers,
        engine="BPFile",
    )
    
    num_cells = domain.topology.index_map(domain.topology.dim).size_global
    print(f"Mesh saved successfully with {num_cells} cells for {scenario} {gdim}D .")

    return domain,facet_markers
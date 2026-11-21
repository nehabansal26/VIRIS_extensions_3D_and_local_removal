from scipy.integrate import cumulative_trapezoid
from dolfinx import fem,geometry
from dolfinx.io import XDMFFile
from mpi4py import MPI
import numpy as np
import pickle
import adios4dolfinx
nan = np.nan


def get_inf_risk(domain, all_locs, sol_ls,scenario):
    
    V = fem.functionspace(domain, ("Lagrange", 1))
    bb_tree = geometry.bb_tree(domain, domain.topology.dim)

    points = np.array(all_locs, dtype=domain.geometry.x.dtype)

    if scenario == "courtroom":
        points[:,:2] += 1e-10
        
        min_coords = domain.geometry.x.min(axis=0) + 1e-10
        max_coords = domain.geometry.x.max(axis=0) - 1e-10
        points[:, :2] = np.clip(points[:, :2], min_coords[:2], max_coords[:2])

    potential_colliding_cells = geometry.compute_collisions_points(bb_tree, points)

    colliding_cells = geometry.compute_colliding_cells(domain, potential_colliding_cells, points)

    points_on_proc = []
    points_ids = []
    cells = []

    for i, point in enumerate(points):
        if len(colliding_cells.links(i)) > 0:
            points_ids.append(i)
            points_on_proc.append(point)
            cells.append(colliding_cells.links(i)[0])
        
    points_on_proc = np.array(points_on_proc, dtype=np.float64).reshape(-1, 3)
    print(f"Points lost: {len(points) - len(points_on_proc)}")
    
    cells = np.array(cells, dtype=np.int32)

    point_sol_time_dict = {}
    for i in range(len(sol_ls)):
        uh = fem.Function(V)
        uh.x.array[:] = sol_ls[i]
        keys = points_ids
        point_sol_time_dict[i] = dict(zip(keys, uh.eval(points_on_proc, cells)))

    return point_sol_time_dict


def get_agent_inf_risk(scenario, gdim, param_dict, domain= None, facet_tags=None, mesh_file="indirect", epoch = None):    
    ## parameters
    start_time=param_dict["start_time"]
    end_time=param_dict["end_time"]
    time_step=param_dict["time_step"]
    name_ext=f"_{param_dict['name_ext']}"

    if epoch:
        agents = pickle.load(open(f"{scenario}/{gdim}D/agents_{epoch}.pkl", "rb"))
    else:
        agents = pickle.load(open(f"{scenario}/{gdim}D/agents.pkl", "rb"))

    sol_ls = pickle.load(open(f"{scenario}/{gdim}D/virus_conc{name_ext}.pkl", "rb"))

    time_steps = np.arange(start_time, end_time, time_step)
    
    if param_dict:
        agent_I = np.log(0.5)/(-param_dict['dm'])
        for agent in agents: agent.I = agent_I

    if mesh_file == 'indirect':
        domain = adios4dolfinx.read_mesh(
                    filename=f"{scenario}/{gdim}D/mesh.bp",
                    engine="BPFile",
                    comm = MPI.COMM_WORLD
                )
        
        cell_markers = adios4dolfinx.read_meshtags(
                        filename=f"{scenario}/{gdim}D/mesh.bp",
                        mesh = domain,
                        meshtag_name="cell_markers",
                        engine="BPFile",
                    )

        facet_tags = adios4dolfinx.read_meshtags(
                            filename=f"{scenario}/{gdim}D/mesh.bp",
                            mesh = domain,
                            meshtag_name="facet_markers",
                            engine="BPFile",
                        )    
        
    elif mesh_file == 'direct':
        domain = domain
        facet_tags = facet_tags
        tdim = domain.topology.dim
        fdim = tdim - 1

        domain.topology.create_entities(fdim)
        domain.topology.create_connectivity(fdim, tdim)

    all_locs = []
    loc_to_id = {}

    for agent in agents:
        agent.location_index = []
        for loc in agent.trajectory:
            if not np.isnan(loc[0]):
                rounded_loc  = tuple(np.round(loc,4))
                if rounded_loc not in loc_to_id.keys():
                    loc_to_id[rounded_loc] = len(all_locs)
                    agent.location_index.append(len(all_locs))
                    if gdim == 2:
                        all_locs.append([loc[0],loc[1],0])
                    else:
                        all_locs.append(loc)
                else:
                    agent.location_index.append(loc_to_id[rounded_loc])
            else:
                agent.location_index.append(nan)
                

    point_sol_time_dict = get_inf_risk(domain, all_locs, sol_ls,scenario)


    for agent in agents:
        agent.virus_load = np.array([])
        agent.risk = np.array([])

    for t_idx in range(len(sol_ls)):
        for agent in agents:
            if agent.infectious == False and not np.isnan(agent.trajectory[t_idx][0]):
                loc_idx = agent.location_index[t_idx]
                try:
                    agent_loc_concentration = point_sol_time_dict[t_idx][loc_idx]
                    virus_load = (1-agent.eta)*agent.event_list[t_idx].activity.p*agent_loc_concentration
                except:
                    print(t_idx,loc_idx)
                    virus_load = agent.virus_load[-1]

                agent.virus_load = np.append(agent.virus_load, virus_load)
            else :
                agent.virus_load = np.append(agent.virus_load, 0)

    for agent in agents:
        if agent.infectious == False:
            agent.risk = 1-np.exp(-cumulative_trapezoid(agent.virus_load,time_steps,initial=0)*agent.I)

    infection_risk_matrix = np.array([time_steps])
    for agent in agents:
        if agent.infectious == False:
            infection_risk_matrix = np.vstack([infection_risk_matrix,agent.risk])
        else:
            infection_risk_matrix = np.vstack([infection_risk_matrix,np.array([nan for i in range(len(time_steps))])])


    pickle.dump(infection_risk_matrix, open(f"{scenario}/{gdim}D/infection_risk_matrix{name_ext}.pkl", "wb")) 


# get_agent_inf_risk("supermarket",3, 28800,46800,60,name_ext='_5MT_12')
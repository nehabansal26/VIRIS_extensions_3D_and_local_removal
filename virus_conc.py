from dolfinx.fem.petsc import assemble_vector, assemble_matrix, create_vector
from dolfinx import geometry,fem,plot
import dolfinx.io.gmsh as gmshio
from dolfinx.io import XDMFFile
from petsc4py import PETSc
from mpi4py import MPI
from tqdm import tqdm
import numpy as np
import pickle
import ufl
import adios4dolfinx


def gaussian_scale(x, agent_loc, sigma, gdim=3):
    diff = x - np.array(agent_loc).reshape(3, 1)  
    squared_dist = np.sum(diff**2, axis=0)       
    return np.exp(-0.5 * squared_dist / sigma**2) / ((2 * np.pi * sigma**2) ** (gdim/2))

def get_scale(agent_loc, V, domain,sigma,gdim=3):
    u_n0 = fem.Function(V)
    u_n0.interpolate(lambda x: gaussian_scale(x,agent_loc,sigma,gdim))
    dx = ufl.dx(domain=domain)
    inital_condt_form = u_n0*dx
    integral = domain.comm.allreduce(fem.assemble_scalar(fem.form(inital_condt_form)), op=MPI.SUM)
    scale_est = 1/integral
    return scale_est

def source_condition(x,agents,sigma, idx=0,dt = 6,gdim=3):
    gauss_val = 0
    tot_inf_agents = 0
    for agent_index, agent in enumerate(agents):
        if agent.infectious == True and not np.isnan(agent.trajectory[idx][0]):
            S0 = agent.mu*(1-agent.eta)*agent.event_list[idx].activity.Rt*dt
            diff = x - np.array(agent.trajectory[idx]).reshape(3, 1)  
            squared_dist = np.sum(diff**2, axis=0)       
            gauss_val += agent.scale[idx]*S0*np.exp(-0.5 * squared_dist / sigma**2) / ((2 * np.pi * sigma**2) ** (gdim/2))
            tot_inf_agents+=1
        else:
            gauss_val += np.zeros(x.shape[1],)
    return gauss_val

def sink_condition(x,agents,sigma, idx=0,gdim=3):
    gauss_val = 0
    for agent in agents:
        if not np.isnan(agent.trajectory[idx][0]):
            R0 = (1-agent.eta)*agent.event_list[idx].activity.p
            diff = x - np.array(agent.trajectory[idx]).reshape(3, 1)  
            squared_dist = np.sum(diff**2, axis=0)       
            gauss_val += agent.scale[idx]*R0*np.exp(-0.5 * squared_dist / sigma**2) / ((2 * np.pi * sigma**2) ** (gdim/2))
        else:
            gauss_val += np.zeros(x.shape[1],)
    return gauss_val

def get_virus_conc(scenario, start_time, end_time, time_step, k, D,rm_ht,gdim=3, sigma =0.2,name_ext='',global_dep_rm = True,domain=None,facet_tags=None,r_d=0,mesh_file="indirect"):
    
    agents = pickle.load(open(f"{scenario}/{gdim}D/agents.pkl", "rb"))

    time_steps = np.arange(start_time, end_time, time_step)
    dt = time_step
    
    if mesh_file == 'indirect':
        # domain_path = f"{scenario}/{gdim}D/mesh.xdmf"
        # with XDMFFile(MPI.COMM_WORLD, domain_path,"r") as infile:
        #     domain = infile.read_mesh()
        #     # Ensure facet entities exist (dim = gdim - 1)
        #     fdim = gdim - 1
        #     tdim = domain.topology.dim
        #     domain.topology.create_entities(fdim)
        #     domain.topology.create_entities(fdim)
        #     domain.topology.create_connectivity(fdim, tdim)

        #     cell_markers_file = infile.read_meshtags(domain, "cell_markers")
        #     facet_markers_file = infile.read_meshtags(domain, "facet_markers")
        #     facet_tags = facet_markers_file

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

    V = fem.functionspace(domain, ("Lagrange", 1))

    ### change the dictionary mapping to index 
    for agent in tqdm(agents):
        uniq_loc = [list(s) for s in set([tuple(loc) for loc in agent.trajectory])]
        tmp_dict = {}
        for loc in uniq_loc:
            tmp_dict["_".join(map(str,np.round(loc,1)))] = get_scale(loc,V,domain,sigma,gdim)
        agent.scale = [tmp_dict["_".join(map(str,np.round(loc,1)))] for loc in agent.trajectory]

    
    u_n = fem.Function(V)
    u_n.name = "u_n"
    u_n.x.array[:] = 0

    uh = fem.Function(V)
    uh.name = "uh"
    uh.x.array[:] = 0

    R = fem.Function(V)
    R.name = "R"
    R.x.array[:] = 0


    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (1 + k * dt + R * dt) * u * v * ufl.dx + D * dt * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx

    if not global_dep_rm:
        ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
        a += r_d * ufl.inner(u, v) * ds
    
    L = u_n  * v * ufl.dx 

    bilinear_form = fem.form(a)
    linear_form = fem.form(L)

    A = assemble_matrix(bilinear_form)
    A.assemble()
    b = assemble_vector(linear_form)

    solver = PETSc.KSP().create(domain.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)

    sol_ls = []
    for i,t in tqdm(enumerate(time_steps)):

        uD = fem.Function(V)
        uD.name = "uD"
        uD.interpolate(lambda x: source_condition(x=x, agents=agents,sigma=sigma, idx=i, dt=dt,gdim=gdim ))
        if gdim == 2:
            uD.x.array[:] =  uD.x.array[:]/rm_ht
        else:
            uD.x.array[:] =  uD.x.array[:]
        uD.x.array[uD.x.array<0] = 0

        if t%dt == 0:
            u_n.x.array[:] = uh.x.array + uD.x.array #* dt
        
            R = fem.Function(V)
            R.name = "R"
            R.interpolate(lambda x: sink_condition(x=x, agents=agents,sigma=sigma, idx=i,gdim=gdim ))
            R.x.array[R.x.array<0] = 0
            
        else :
            u_n.x.array[:] = uh.x.array
            R = fem.Constant(domain, 0.0)
            
        bilinear_form = fem.form(a)
        linear_form = fem.form(L)
        
        A = assemble_matrix(bilinear_form)
        A.assemble()
        
        # Update the right hand side reusing the initial vector
        with b.localForm() as loc_b:
            loc_b.set(0)
        assemble_vector(b, linear_form)

        # Solve linear problem
        solver.solve(b, uh.x.petsc_vec)
        uh.x.scatter_forward()
        
        uh.x.array[uh.x.array<0] = 0

        sol_ls.append(uh.x.array.copy())
        
    pickle.dump(sol_ls, open(f"{scenario}/{gdim}D/virus_conc{name_ext}.pkl","wb"))
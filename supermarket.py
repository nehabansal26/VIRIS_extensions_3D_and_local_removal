# %% [markdown]
# ## Command to run the jupyter notebook in backend
# jupyter nbconvert \
#     --to notebook \
#     --execute \
#     --ExecutePreprocessor.timeout=-1 \
#     main_final.ipynb \
#     --output main_final_executed1.ipynb

# %% [markdown]
# # Python libraries and settings for visualisation

# %%
from random import * 
import os
from time import time
import pyvista as pv ## for 3D visualisation of virus concentration
import pickle ## for saving results
import matplotlib.pyplot as plt ## for plots
import seaborn as sns ## for plots
import adios4dolfinx
sns.set_style("darkgrid")
pv.set_jupyter_backend("static") ## to visualise results in a non-interactive manner


# %%
from topology_generation import * ## module for creating 3D geometry of an indoor layout
from gmsh_creation import * ## module for generating a mesh
from agents_schedules import * ## module for creating agents' schedules
from agent_customization import * ## module for agent-base model, generating agents' trajectories
from virus_conc import * ## module for solving reaction-diffusion equation (airborne transmission model)
from infection_risk import * ## module to estimate probability of estimation

# %%
## settings for standard format of plots and LateX font
from matplotlib.ticker import FormatStrFormatter
import matplotlib as mpl

mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["font.family"] = "STIXGeneral"
fontsize = 25
mpl.rcParams.update({
    "figure.figsize": (8,6),
    "figure.dpi": 300,

    "font.size": fontsize,
    "axes.labelsize": fontsize,
    "axes.titlesize": fontsize,
    "legend.fontsize": fontsize,

    "xtick.labelsize": fontsize,
    "ytick.labelsize": fontsize,

    "axes.linewidth": 1.5,
    "lines.linewidth": 2.5,

    "xtick.direction": "in",
    "ytick.direction": "in",

    "xtick.major.size": 6,
    "ytick.major.size": 6,

    "legend.frameon": False
})

## linestyles and markers for plots
linestyles = ['-', '--', '-.','-', '--',  '-.','-', '--',  '-.']
markers = ['o','s','^','*','v','p','P','X','H']

## colour pallete, colour blind friendly
colors = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7"   # purple
]

# %% [markdown]
# # Simulation parameters and common functions

# %%
## diffusion coeff formula 
def diffusion_coeff(lambda_,leng,wd,ht):
    D = 0.8*lambda_*np.power(leng*wd*ht, 2/3)
    return D

## function to switch between global and local removal due to surface deposition
def removal_params(beta_, lambda_, gamma_, global_ = True):
    if global_ :
        return beta_ + lambda_ + gamma_
    else:
        return beta_ + lambda_

## function to bin the customers' entry time into the supermarket
def half_hour_bin(x):
    if x>=8 and x<=8.5:
        return "8:00-8:30"
    elif x>=9 and x<=9.5:
        return "9:00-9:30"
    elif x>=10 and x<=10.5:
        return "10:00-10:30"
    elif x>=11 and x<=11.5:
        return "11:00-11:30"
    else:
        return "Other"

# %% [markdown]
# ## Primary params

# %%
## fixed and primary parameters
### all the time params are in seconds and dimension params are in meters
parameters_dict = {
"supermarket": {"L": 14,
               "W": 14,
                "H":3,
                "dm": 100, 
                "mu": 0.065,
                "eta": 0.0,
                "lambda_ACH": 3.3e-5,  ## air changes per sec
                "start_time": 8*3600, 
                "end_time": 13*3600,
                "time_step": 6}
}

beta_rate = 1.7e-4 ## virus deactivation rate per sec
gamma_rate = 1.1e-4 ## deposition removal rate per sec

## meshing param, same for all scenarioes
h = 0.2

## diffusion coefficient estimation
for indoor_set, param_dict in parameters_dict.items():
    if indoor_set in ["courtroom","supermarket"]: 
        parameters_dict[indoor_set]['D'] =  diffusion_coeff(param_dict['lambda_ACH'], param_dict['L'], param_dict['W'], param_dict['H'])
    elif indoor_set == "carehome":
        parameters_dict[indoor_set]['D'] =  diffusion_coeff(param_dict['lambda_ACH'],4,6,3) ## common room dimensions, where interaction takes place

# %% [markdown]
# ## Folder creating for storing results

# %%
for indoor_set in parameters_dict.keys():
    os.makedirs(f"{indoor_set}", exist_ok=True) ## create folder if doesn't exist
    for gdim in [2,3]:
        os.makedirs(f"{indoor_set}/{gdim}D", exist_ok=True) ## create folder if doesn't exist

# %% [markdown]
# # Simulations for three single-storey buildings (VIRIS-2D and VIRIS-3D)
# Estimating infection risk for airborne transmission model in a 2D domain (VIRIS framework) and a 3D domain (VIRIS-3D framework).

# %% [markdown]
# ## Derived params

# %%
global_dep_removal = True

for indoor_set, param_dict in parameters_dict.items():
    parameters_dict[indoor_set]['k'] = removal_params(beta_rate, param_dict['lambda_ACH'], gamma_rate, global_ = global_dep_removal)
    parameters_dict[indoor_set]['global_dep_removal'] = global_dep_removal

# %% [markdown]
# ## Main function

# %%
scenario_function_dict = {"courtroom":[courtroom, courtroom_schedule, courtroom_mesh,courtroom_mesh],
                          "carehome":[carehome,carehome_schedule, carehome_supermarket_2Dmesh,carehome_supermarket_3Dmesh],
                          "supermarket":[supermarket, supermarket_schedule, carehome_supermarket_2Dmesh,carehome_supermarket_3Dmesh]
                          }


def run_sim(scenario, param_dict, gdim,mesh_file="indirect"):
    computation_time = [[scenario, gdim, time()]]

    print(f"Running for {gdim}D domain")

    
    ### 1. Create topologic geometry
    scenario_function_dict[scenario][0](param_dict["W"],
                                        param_dict["L"],
                                        param_dict["H"],
                                        exterior_wall_thickness=0.3, 
                                        gdim=gdim
                                        )
    computation_time.append([scenario, gdim, time()])

    ### 2. Create agents schedules
    scenario_function_dict[scenario][1](mu = param_dict['mu'],
                                        eta = param_dict['eta'],
                                        gdim = gdim
                                        )
    computation_time.append([scenario, gdim, time()])

    ### 3. Create mesh
    if gdim == 2:
        domain , facet_tags = scenario_function_dict[scenario][2](param_dict["L"],
                                            param_dict["W"],
                                            param_dict["H"],
                                            scenario = scenario,
                                            mesh_size=h,gdim=gdim)
    elif gdim == 3:
        domain , facet_tags = scenario_function_dict[scenario][3](param_dict["L"],
                                            param_dict["W"],
                                            param_dict["H"],
                                            scenario = scenario,
                                            mesh_size=h,gdim=gdim)
    computation_time.append([scenario, gdim, time()])

    ### 4. Create agents
    agent_creation(gdim=gdim,
                    dm=param_dict['dm'],
                    start_time=param_dict["start_time"],
                    end_time=param_dict["end_time"],
                    time_step=param_dict["time_step"],
                    scenario=scenario
                    )
    computation_time.append([scenario, gdim, time()])
    
    ### 5. Compute virus concentration
    get_virus_conc(scenario=scenario,
                    start_time=param_dict["start_time"],
                    end_time=param_dict["end_time"],
                    time_step=param_dict["time_step"],
                    k=param_dict["k"],
                    D=param_dict["D"],
                    rm_ht=param_dict["H"],
                    gdim=gdim,
                    sigma=0.2,
                    global_dep_rm=param_dict['global_dep_removal'],
                    domain=domain,
                    facet_tags=facet_tags,
                    mesh_file=mesh_file,
                    name_ext=f"_{mesh_file}_{param_dict['global_dep_removal']}",
                    )
    computation_time.append([scenario, gdim, time()])

    ### 6. Compute infection risk
    get_agent_inf_risk(scenario=scenario,
                    gdim=gdim,
                    start_time=param_dict["start_time"],
                    end_time=param_dict["end_time"],
                    time_step=param_dict["time_step"],
                    name_ext=f"_{mesh_file}_{param_dict['global_dep_removal']}", ## infection risk filename for w.r.t changing parameter values apart from the default ones
                    domain = domain,
                    facet_tags= facet_tags,
                    mesh_file = mesh_file,
                    )
    computation_time.append([scenario, gdim, time()])
    
    print(f"Simulation complete in {gdim}D domain for a {scenario}!")

    pickle.dump(computation_time, open(f"{scenario}/{gdim}D/computation_time_{mesh_file}_{param_dict['global_dep_removal']}.pkl","wb"))


# %% [markdown]
# ## Supermarket

# %%
scenario = "supermarket"
param_dict = parameters_dict[scenario]
mesh_file = "indirect"

print(f"Running {scenario} simulations...")    

for gdim in [2,3]:
    run_sim(scenario, param_dict, gdim, mesh_file)
        

# %%
scenario = "supermarket"

agent_schedule_df = pickle.load(open(f"{scenario}/schedule_df.pkl", "rb"))
agent_schedule_df['row_num'] =  agent_schedule_df.sort_values(['AgentName','Start_Time']).groupby(['AgentName']).cumcount() + 1
agent_schedule_df = agent_schedule_df.loc[agent_schedule_df['row_num'] == 9].copy()
agent_schedule_df['start_time'] = agent_schedule_df['Start_Time']/3600
agent_schedule_df['end_time'] = agent_schedule_df['End_Time']/3600
agent_schedule_df['hr_range'] = np.round(agent_schedule_df['start_time'],2)
agent_schedule_df['half_hour_bin'] = agent_schedule_df['hr_range'].apply(half_hour_bin)


agent_schedule_df = agent_schedule_df.sort_values(['AgentName', 'row_num'])


for gdim in [2,3]:
    tmp_df = pd.DataFrame(pickle.load( open(f"{scenario}/{gdim}D/infection_risk_matrix_{mesh_file}_{global_dep_removal}.pkl", "rb"))\
                          [1:,-1],columns=[f'final_inf_risk']).\
                            reset_index().\
                            rename(columns={'index':'AgentName'})
    
    tmp_df = pd.merge(agent_schedule_df,tmp_df,on='AgentName')
    df_plot = tmp_df[tmp_df.half_hour_bin != "Other"].drop(columns=['AgentName']).dropna()

    plt.figure()
    sns.boxplot(
        data=df_plot,
        x='half_hour_bin', 
        y='final_inf_risk',
        palette='Set2'    
    )
    plt.ylim(-0.1,1.1)
    plt.yticks(np.arange(0,1.2,0.2))
    plt.xlabel("")
    plt.ylabel("Infection risk ($p$)", fontsize=20)
    plt.xticks(ticks= range(len(df_plot['half_hour_bin'].unique())),
                labels=['8-8:30am','9-9:30am', '10-10:30am','11-11:30am'], fontsize=22)
    plt.savefig(f"{scenario}/{scenario}_{gdim}D_inf_risk.png",bbox_inches='tight')

# %% [markdown]
# # Local surface removal rate estimation ($\alpha$)

# %%
scenario_function_dict = {"courtroom":[courtroom, courtroom_schedule, courtroom_mesh,courtroom_mesh],
                          "carehome":[carehome,carehome_schedule, carehome_supermarket_2Dmesh,carehome_supermarket_3Dmesh],
                          "supermarket":[supermarket, supermarket_schedule, carehome_supermarket_2Dmesh,carehome_supermarket_3Dmesh]
                          }


# %%
## all scenarioes
mesh_file = "indirect"
for scenario in parameters_dict.keys():
    gdim = 3
    h = 0.2
    param_dict = parameters_dict[scenario]

    # domain , facet_tags = scenario_function_dict[scenario][3](param_dict["L"],
    #                                             param_dict["W"],
    #                                             param_dict["H"],
    #                                             scenario = scenario,
    #                                             mesh_size=h,gdim=gdim)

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

    virus_conc_3D = pickle.load(open(f"{scenario}/{gdim}D/virus_conc_{mesh_file}_{global_dep_removal}.pkl","rb"))

    V = fem.functionspace(domain, ("Lagrange", 1))

    time_steps = np.arange(parameters_dict[scenario]['start_time'], parameters_dict[scenario]['end_time'], parameters_dict[scenario]['time_step'])

    total_conc_ls_domain = []
    total_conc_ls_boundary = []
    for i in range(len(virus_conc_3D)):
        u_n0 = fem.Function(V)
        u_n0.x.array[:] = virus_conc_3D[i]

        ## integral over domain volume
        dx = ufl.dx(domain=domain)
        integral_domain = domain.comm.allreduce(fem.assemble_scalar(fem.form(u_n0*dx)), op=MPI.SUM)
        total_conc_ls_domain.append(integral_domain*gamma_rate)

        ## integral over boundary surfaces
        ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
        integral_boundary = domain.comm.allreduce(fem.assemble_scalar(fem.form(u_n0*ds)), op=MPI.SUM)
        total_conc_ls_boundary.append(integral_boundary)
        
    virus_conc_global_rm = cumulative_trapezoid(total_conc_ls_domain,time_steps,initial=0)[-1]
    virus_conc_local_rm = cumulative_trapezoid(total_conc_ls_boundary,time_steps,initial=0)[-1]

    parameters_dict[scenario]['r_d'] = virus_conc_global_rm/virus_conc_local_rm

    print(f"Local surface removal rate is computed for {scenario}!")

# %% [markdown]
# # Simulations for three single-storey buildings (VIRIS-3D and VIRIS 2.0)

# %% [markdown]
# ## Derived params

# %%
global_dep_removal = False

for indoor_set, param_dict in parameters_dict.items():
    parameters_dict[indoor_set]['k'] = removal_params(beta_rate, param_dict['lambda_ACH'], gamma_rate, global_ = global_dep_removal)
    parameters_dict[indoor_set]['global_dep_removal'] = global_dep_removal

# %% [markdown]
# ## Supermarket

# %%
scenario = "supermarket"
param_dict = parameters_dict[scenario]
mesh_file = "indirect"

print(f"Running {scenario} simulations...")    

gdim = 3
run_sim(scenario, param_dict, gdim, mesh_file)
        

# %%
scenario = "supermarket"
name_ext = f"{mesh_file}_{global_dep_removal}"

agent_schedule_df = pickle.load(open(f"{scenario}/schedule_df.pkl", "rb"))
agent_schedule_df['row_num'] =  agent_schedule_df.sort_values(['AgentName','Start_Time']).groupby(['AgentName']).cumcount() + 1
agent_schedule_df = agent_schedule_df.loc[agent_schedule_df['row_num'] == 9].copy()
agent_schedule_df['start_time'] = agent_schedule_df['Start_Time']/3600
agent_schedule_df['end_time'] = agent_schedule_df['End_Time']/3600
agent_schedule_df['hr_range'] = np.round(agent_schedule_df['start_time'],2)
agent_schedule_df['half_hour_bin'] = agent_schedule_df['hr_range'].apply(half_hour_bin)


agent_schedule_df = agent_schedule_df.sort_values(['AgentName', 'row_num'])


gdim = 3
tmp_df = pd.DataFrame(pickle.load( open(f"{scenario}/{gdim}D/infection_risk_matrix_{name_ext}.pkl", "rb"))\
                        [1:,-1],columns=[f'final_inf_risk']).\
                        reset_index().\
                        rename(columns={'index':'AgentName'})

tmp_df = pd.merge(agent_schedule_df,tmp_df,on='AgentName')
df_plot = tmp_df[tmp_df.half_hour_bin != "Other"].drop(columns=['AgentName']).dropna()

plt.figure()
sns.boxplot(
    data=df_plot,
    x='half_hour_bin', 
    y='final_inf_risk',
    palette='Set2'    
)
plt.ylim(-0.1,1.1)
plt.yticks(np.arange(0,1.2,0.2))
plt.xlabel("")
plt.ylabel("Infection risk ($p$)", fontsize=20)
plt.xticks(ticks= range(len(df_plot['half_hour_bin'].unique())),
            labels=['8-8:30am','9-9:30am', '10-10:30am','11-11:30am'], fontsize=22)
plt.savefig(f"{scenario}/{scenario}_{gdim}D_inf_risk_{name_ext}.png",bbox_inches='tight')


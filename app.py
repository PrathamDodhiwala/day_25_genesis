import io
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title='GENESIS · Evolutionary Intelligence', page_icon='🧬', layout='wide', initial_sidebar_state='expanded')
BG='#0a0e16'; PANEL='#141b28'; LINE='#293448'; WHITE='#eff4fc'; MUTED='#91a1b8'; LIME='#b6ff5c'; VIOLET='#ad92ff'; CYAN='#55e3e6'
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif;color:#eff4fc!important}
.stApp,[data-testid="stAppViewContainer"]{background:#0a0e16!important}
[data-testid="stSidebar"],[data-testid="stSidebarContent"]{background:#101622!important;border-right:1px solid #293448!important}
[data-testid="stSidebar"] *{color:#eaf1ff!important}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p{color:#eaf1ff!important}
[data-testid="stHeader"]{background:transparent!important}
.block-container{max-width:1550px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.04em!important;color:#f0f5ff!important}
[data-testid="stMetric"]{background:#141b28;border:1px solid #293448;border-radius:15px;padding:16px 20px}
[data-testid="stMetricLabel"] *,[data-testid="stMetricValue"] *{color:#f0f5ff!important}
[data-testid="stMetricValue"]{font-family:'Space Grotesk',sans-serif;font-size:2rem}
.stButton>button[kind="primary"]{background:#b6ff5c!important;color:#0a0e16!important;border:0!important;font-weight:800!important}
.stButton>button{border-radius:10px!important;border:1px solid #40506a!important;background:#202a3c!important;color:#f0f5ff!important}
.stButton>button:hover{border-color:#b6ff5c!important}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,.stNumberInput input{background:#1c2636!important;color:#f0f5ff!important;border-color:#40506a!important}
[data-baseweb="select"] *{color:#f0f5ff!important}
[role="listbox"],[role="option"]{background:#1c2636!important;color:#f0f5ff!important}
[data-testid="stSlider"] *{color:#eaf1ff!important}
[data-testid="stAlert"]{background:#1b2637!important;color:#f0f5ff!important}
[data-testid="stDataFrame"]{border:1px solid #293448;border-radius:12px;overflow:hidden}
[data-testid="stRadio"] label{background:#192234!important;border-radius:9px;padding:8px 10px!important;margin-bottom:5px}
[data-testid="stRadio"] label:has(input:checked){background:#263b2c!important;border:1px solid #729f4a}
.hero{background:linear-gradient(115deg,#151e2d 0%,#111a2c 60%,#172821 100%);border:1px solid #334353;border-radius:22px;padding:26px 30px;margin-bottom:22px;position:relative}
.eyebrow{font-size:11px;letter-spacing:.2em;font-weight:800;color:#b6ff5c;margin-bottom:9px}
.hero h1{font-size:clamp(32px,4vw,53px);margin:0 0 7px!important;line-height:1.1}
.hero p{color:#aab9cb;font-size:14px;margin:0;max-width:790px}
.panel-label{font-size:12px;letter-spacing:.13em;color:#b6ff5c;font-weight:800;text-transform:uppercase;margin:18px 0 9px}
.sidebar-brand{font-family:'Space Grotesk';font-size:30px;font-weight:800;letter-spacing:-.07em;color:#b6ff5c!important}
.sidebar-sub{font-size:10px;letter-spacing:.19em;color:#91a1b8!important;margin-bottom:24px}
.note{border-left:3px solid #b6ff5c;background:#17231e;padding:13px 17px;border-radius:0 10px 10px 0;color:#c4d3c6;font-size:13px;margin:12px 0}
</style>''', unsafe_allow_html=True)

OBJECTIVES={
 'Rastrigin · rugged multimodal':(-5.12,5.12),
 'Ackley · many local minima':(-5.0,5.0),
 'Rosenbrock · curved valley':(-3.0,3.0),
 'Sphere · convex baseline':(-5.0,5.0),
}
def fitness(points, objective):
 x=points[...,0];y=points[...,1]
 if objective.startswith('Rastrigin'): return 20+x*x+y*y-10*(np.cos(2*np.pi*x)+np.cos(2*np.pi*y))
 if objective.startswith('Ackley'): return -20*np.exp(-.2*np.sqrt(.5*(x*x+y*y)))-np.exp(.5*(np.cos(2*np.pi*x)+np.cos(2*np.pi*y)))+np.e+20
 if objective.startswith('Rosenbrock'): return (1-x)**2+100*(y-x*x)**2
 return x*x+y*y

def evolve(objective, size, generations, mutation, elite, seed):
 rng=np.random.default_rng(seed); low,high=OBJECTIVES[objective];pop=rng.uniform(low,high,(size,2));history=[];snapshots=[];best_ever=np.inf;best_point=None
 for gen in range(generations+1):
  scores=fitness(pop,objective);order=np.argsort(scores);pop=pop[order];scores=scores[order]
  if float(scores[0])<best_ever:best_ever=float(scores[0]);best_point=pop[0].copy()
  history.append({'generation':gen,'best_fitness':best_ever,'generation_best':float(scores[0]),'median_fitness':float(np.median(scores)),'mean_fitness':float(np.mean(scores)),'diversity':float(np.mean(np.std(pop,axis=0)))})
  snapshots.append(pop.copy())
  if gen==generations:break
  keep=max(2,int(round(size*elite)));next_pop=[p.copy() for p in pop[:keep]]
  pool=max(3,size//2)
  while len(next_pop)<size:
   a,b=pop[rng.integers(0,pool,2)];alpha=rng.uniform(-.2,1.2);child=alpha*a+(1-alpha)*b
   if rng.random()<mutation:child+=rng.normal(0,(high-low)*.09,2)
   next_pop.append(np.clip(child,low,high))
  pop=np.array(next_pop)
 return pd.DataFrame(history),snapshots,best_point,best_ever

def fig_base(fig,height=420):
 fig.update_layout(height=height,margin=dict(l=15,r=15,t=30,b=18),paper_bgcolor=PANEL,plot_bgcolor=PANEL,font=dict(color=WHITE,family='DM Sans'),legend=dict(orientation='h',y=1.12),xaxis=dict(gridcolor=LINE,zerolinecolor=LINE),yaxis=dict(gridcolor=LINE,zerolinecolor=LINE))
 return fig

def surface(objective,pop=None,three_d=False):
 low,high=OBJECTIVES[objective];axis=np.linspace(low,high,85);x,y=np.meshgrid(axis,axis);z=fitness(np.stack([x,y],axis=-1),objective)
 if three_d:
  fig=go.Figure(go.Surface(x=x,y=y,z=z,colorscale=[[0,'#172b2b'],[.3,'#316b6c'],[.65,'#7254b2'],[1,'#e1b676']],opacity=.95,showscale=False))
  if pop is not None:fig.add_trace(go.Scatter3d(x=pop[:,0],y=pop[:,1],z=fitness(pop,objective)+.04*np.ptp(z),mode='markers',marker=dict(size=4,color=LIME),name='Population'))
  fig.update_layout(scene=dict(bgcolor=PANEL,xaxis=dict(backgroundcolor=PANEL,color=WHITE),yaxis=dict(backgroundcolor=PANEL,color=WHITE),zaxis=dict(backgroundcolor=PANEL,color=WHITE)),height=510)
 else:
  fig=go.Figure(go.Contour(x=axis,y=axis,z=z,colorscale=[[0,'#102c2b'],[.25,'#24595c'],[.5,'#57498e'],[.75,'#ac709d'],[1,'#e6aa65']],contours=dict(showlabels=False),colorbar=dict(title='Cost')))
  if pop is not None:fig.add_trace(go.Scatter(x=pop[:,0],y=pop[:,1],mode='markers',marker=dict(color=LIME,size=8,line=dict(color='#07101a',width=1)),name='Candidate solutions'))
  fig.update_yaxes(scaleanchor='x',scaleratio=1)
 return fig_base(fig,510 if three_d else 470)

with st.sidebar:
 st.markdown('<div class="sidebar-brand">◈ GENESIS</div><div class="sidebar-sub">EVOLUTIONARY INTELLIGENCE / 025</div>',unsafe_allow_html=True)
 page=st.radio('WORKSPACE',['◉  Evolution Console','⌁  Fitness Landscape','◷  Generation Analytics','▤  Data & Export'],label_visibility='collapsed')
 st.markdown('---')
 st.markdown('<div class="panel-label">Experiment configuration</div>',unsafe_allow_html=True)
 objective=st.selectbox('Optimization objective',list(OBJECTIVES))
 size=st.slider('Population size',20,180,80,10)
 generations=st.slider('Generations',10,160,65,5)
 mutation=st.slider('Mutation probability',0.0,0.9,0.22,.01)
 elite=st.slider('Elite retention',0.05,0.4,0.12,.01)
 seed=st.number_input('Random seed',0,100000,25,1)
 st.caption('All experiments are reproducible. The genetic algorithm minimizes a 2D objective.')

params=(objective,size,generations,mutation,elite,int(seed))
@st.cache_data(show_spinner=False)
def run_cached(p):return evolve(*p)
history,snapshots,best_point,best_cost=run_cached(params)

st.markdown('<div class="hero"><div class="eyebrow">RESEARCH SERIES / DAY 25 OF 60</div><h1>Evolution, engineered.</h1><p>Explore how selection, crossover and mutation navigate complex optimization landscapes. Real genetic-algorithm runs, interactive populations, and reproducible experiments.</p></div>',unsafe_allow_html=True)

if page.startswith('◉'):
 c1,c2,c3,c4=st.columns(4)
 c1.metric('BEST OBJECTIVE',f'{best_cost:.5f}')
 c2.metric('GENERATIONS',f'{generations}')
 c3.metric('POPULATION',f'{size}')
 c4.metric('FINAL DIVERSITY',f'{history.diversity.iloc[-1]:.3f}')
 left,right=st.columns([1.85,1],gap='large')
 with left:
  st.markdown('<div class="panel-label">01 / Population field</div>',unsafe_allow_html=True)
  frame=st.slider('Inspect generation',0,generations,generations,key='console_gen')
  st.plotly_chart(surface(objective,snapshots[frame]),use_container_width=True)
 with right:
  st.markdown('<div class="panel-label">02 / Convergence telemetry</div>',unsafe_allow_html=True)
  fig=go.Figure();fig.add_trace(go.Scatter(x=history.generation,y=history.best_fitness,name='Best so far',line=dict(color=LIME,width=3)));fig.add_trace(go.Scatter(x=history.generation,y=history.median_fitness,name='Median',line=dict(color=VIOLET,width=2)))
  fig.update_yaxes(type='log' if history.best_fitness.min()>0 else 'linear',title='Objective value')
  st.plotly_chart(fig_base(fig,300),use_container_width=True)
  st.markdown('<div class="panel-label">03 / Best discovered coordinates</div>',unsafe_allow_html=True)
  a,b=st.columns(2);a.metric('X',f'{best_point[0]:+.4f}');b.metric('Y',f'{best_point[1]:+.4f}')
  st.markdown('<div class="note">Lower objective values are better. This is a stochastic search algorithm; convergence to the global optimum is not guaranteed.</div>',unsafe_allow_html=True)
 st.markdown('<div class="panel-label">04 / Population evolution</div>',unsafe_allow_html=True)
 fig=go.Figure();fig.add_trace(go.Scatter(x=history.generation,y=history.diversity,fill='tozeroy',line=dict(color=CYAN,width=2),fillcolor='rgba(85,227,230,.13)',name='Diversity'))
 st.plotly_chart(fig_base(fig,220),use_container_width=True)
elif page.startswith('⌁'):
 st.markdown('## Fitness Landscape')
 st.caption('Rotate the 3D landscape or inspect contour bands. Candidate solutions are plotted above the surface.')
 frame=st.slider('Generation to inspect',0,generations,generations,key='landscape_gen')
 mode=st.radio('Visualization',['3D surface','2D contour'],horizontal=True)
 st.plotly_chart(surface(objective,snapshots[frame],mode=='3D surface'),use_container_width=True)
 st.markdown('<div class="panel-label">Objective reference</div>',unsafe_allow_html=True)
 st.write({'Rastrigin · rugged multimodal':'Many regularly spaced local minima; global minimum at (0, 0).','Ackley · many local minima':'Nearly flat outer region and a central basin; global minimum at (0, 0).','Rosenbrock · curved valley':'Narrow curved valley; global minimum at (1, 1).','Sphere · convex baseline':'Simple convex objective; global minimum at (0, 0).'}[objective])
elif page.startswith('◷'):
 st.markdown('## Generation Analytics')
 st.caption('Compare the best candidate with the typical candidate and inspect population diversity.')
 a,b=st.columns(2)
 with a:
  fig=go.Figure()
  for key,name,color in [('best_fitness','Best so far',LIME),('generation_best','Best in generation',CYAN),('median_fitness','Median',VIOLET)]:fig.add_trace(go.Scatter(x=history.generation,y=history[key],name=name,line=dict(color=color,width=2)))
  st.plotly_chart(fig_base(fig,380),use_container_width=True)
 with b:
  fig=go.Figure(go.Scatter(x=history.generation,y=history.diversity,mode='lines',line=dict(color='#f5ad72',width=3),fill='tozeroy',fillcolor='rgba(245,173,114,.12)'))
  st.plotly_chart(fig_base(fig,380),use_container_width=True)
 st.markdown('### Generation log')
 st.dataframe(history.sort_values('generation',ascending=False),use_container_width=True,hide_index=True)
else:
 st.markdown('## Research Data & Export')
 st.caption('Download a complete record of the genetic algorithm run and its final population.')
 st.download_button('Download generation history · CSV',history.to_csv(index=False).encode(),'genesis_generation_history.csv','text/csv',use_container_width=True)
 final=snapshots[-1];final_df=pd.DataFrame({'x':final[:,0],'y':final[:,1],'objective':fitness(final,objective)})
 st.download_button('Download final population · CSV',final_df.to_csv(index=False).encode(),'genesis_final_population.csv','text/csv',use_container_width=True)
 report={'project':'GENESIS Day 25','objective':objective,'population':size,'generations':generations,'mutation_probability':mutation,'elite_fraction':elite,'seed':int(seed),'best_coordinates':best_point.tolist(),'best_objective':best_cost,'note':'Stochastic genetic algorithm; not guaranteed to find global optimum.'}
 st.download_button('Download experiment manifest · JSON',json.dumps(report,indent=2),'genesis_experiment.json','application/json',use_container_width=True)
 st.markdown('### Final candidate population')
 st.dataframe(final_df.sort_values('objective').reset_index(drop=True),use_container_width=True,hide_index=True)
 st.markdown('<div class="note">Algorithm: elitism, biased parent sampling, arithmetic crossover, Gaussian mutation, bounded search. Fitness is evaluated directly for every candidate.</div>',unsafe_allow_html=True)

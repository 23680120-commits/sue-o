import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title='Sleep Analytics', layout='wide')
PURPLE = '#7041B5'
px.defaults.template = 'plotly_white'
px.defaults.color_discrete_sequence = [PURPLE, '#A78BFA', '#147D83', '#D97706', '#64748B', '#BE5675']
st.markdown('''<style>
[data-testid="stMetric"] {border:1px solid #ddd6fe;border-radius:12px;padding:16px;}
[data-testid="stSidebar"] {background:#f5f3ff;}
h1,h2,h3 {letter-spacing:-0.025em;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def cargar_datos():
    # Fecha (día), duración en horas:minutos, transcrita del código original.
    meses = {
      2:'21=0:26 22=7:07 23=9:39 24=5:33 25=6:47 26=6:16 27=5:00',
      3:'2=7:44 3=5:36 4=7:08 5=6:18 7=8:09 18=7:06 19=5:51 20=7:46 21=8:42 22=7:50 23=8:07 24=6:47 25=7:55 26=7:46 27=7:54 28=7:15 29=1:33',
      4:'5=6:20 6=6:41 7=2:40 8=8:42 9=7:00 10=10:19 11=9:06 12=9:30 13=7:36 14=6:47 15=7:30 16=6:40 17=7:21 20=7:02 21=6:59 22=6:05 23=7:19 24=8:56 25=6:41 26=7:27 27=7:00 28=7:35 29=7:21 30=6:39',
      5:'1=9:55 28=8:10 30=9:38',
      6:'1=4:23 3=8:40 4=7:19 5=9:34 6=7:29 7=8:17 8=8:24 11=8:26 12=7:52 13=10:24 14=8:47 17=8:05 18=8:00 19=9:42 20=11:52 22=8:27 23=7:07 24=7:13 25=7:26 26=7:48 29=4:25 30=8:10',
      7:'1=7:03 16=6:42 17=7:52 18=8:49 20=7:52 21=8:37 22=7:32 23=1:36 24=8:09 25=8:13 26=8:43 27=8:01 28=7:31 31=8:19',
      8:'2=8:06 3=6:50 4=8:37 5=6:52 6=7:52 7=8:27 8=8:46 10=9:00 11=8:13 12=8:16 13=7:52 14=8:32 15=7:45 16=6:57 20=9:02 21=7:46 24=7:42 25=3:53 26=5:20 27=6:19 28=7:50 29=7:32 31=6:55',
      9:'1=8:06 2=6:54 3=7:53 4=6:30 5=7:56 6=7:58 7=6:43 8=7:09 9=5:35 10=7:52 11=8:27 15=6:34 16=9:34 17=6:57 18=9:43 19=8:56 21=7:20'}
    filas=[]
    for mes, texto in meses.items():
        for registro in texto.split():
            dia, duracion = registro.split('=')
            h,m = map(int,duracion.split(':'))
            filas.append((pd.Timestamp(2026,mes,int(dia)),h+m/60))
    obs=pd.DataFrame(filas,columns=['fecha','horas'])
    df=pd.DataFrame({'fecha':pd.date_range(obs.fecha.min(),obs.fecha.max())}).merge(obs,on='fecha',how='left')
    huecos=pd.to_datetime('2026-02-28 2026-03-01 2026-03-06 2026-04-18 2026-04-19 2026-06-02 2026-06-09 2026-06-10 2026-06-15 2026-06-16 2026-06-21 2026-07-19 2026-08-01 2026-08-09 2026-08-22 2026-08-23 2026-09-12 2026-09-13 2026-09-14 2026-09-20'.split())
    df['estado']=np.where(df.horas.notna(),'Medido',np.where(df.fecha.isin(huecos),'Sin reloj identificado','Sin información'))
    df['id']=[f'NOCHE-{i+1:03}' for i in range(len(df))]
    df['dia']=df.fecha.dt.dayofweek.map(dict(enumerate(DIAS)))
    df['tipo']=np.where(df.fecha.dt.dayofweek>=5,'Fin de semana','Entre semana')
    df['anterior']=df.horas.shift(1)
    df['variacion']=(df.horas-df.anterior).abs()
    return df

DIAS=['Lunes','Martes','Miércoles','Jueves','Viernes','Sábado','Domingo']
raw=cargar_datos()
with st.sidebar:
    st.title('Sleep Analytics')
    st.caption('Huawei Band 10 · Estudio personal')
    fechas=st.date_input('Periodo', (raw.fecha.min().date(),raw.fecha.max().date()), min_value=raw.fecha.min().date(),max_value=raw.fecha.max().date())
    meta=st.slider('Meta personal de duración (h)',7.0,9.0,7.0,0.5)
    modulo=st.radio('Explorar investigación',['1. Situación y datos','2. Exploración','3. Preparación','4. Inferencia','5. Segmentación','6. Decisiones'])
if len(fechas)!=2:
    st.info('Selecciona las dos fechas del periodo.'); st.stop()
df=raw[raw.fecha.between(pd.Timestamp(fechas[0]),pd.Timestamp(fechas[1]))].copy()
obs=df.dropna(subset=['horas']).copy()
x=obs.horas
if len(x)<2:
    st.warning('Selecciona un periodo con al menos dos mediciones.'); st.stop()
q1,q3=x.quantile([.25,.75]); iqr=q3-q1
lo,hi=q1-1.5*iqr,q3+1.5*iqr
obs['atipico']=~obs.horas.between(lo,hi)
obs['bajo_meta']=obs.horas<meta
# Pares reales consecutivos, ambos dentro del periodo seleccionado.
pares=obs.dropna(subset=['anterior']).loc[lambda d:d.fecha>pd.Timestamp(fechas[0])].copy()

st.title('Duración y regularidad del sueño')
st.caption(f'{fechas[0]} — {fechas[1]} | Análisis de registros personales, no diagnóstico clínico')
a,b,c,d=st.columns(4)
a.metric('Noches medidas',len(obs)); b.metric('Mediana',f'{x.median():.2f} h'); c.metric('Bajo la meta',f'{obs.bajo_meta.mean():.1%}'); d.metric('Cobertura',f'{len(obs)/len(df):.1%}')
st.divider()

def graf(fig):
    st.plotly_chart(fig,use_container_width=True)

def resumen_dias():
    return obs.groupby('dia').agg(Noches=('horas','size'),Media=('horas','mean'),Mediana=('horas','median'),Desviacion=('horas','std'),Bajo_meta=('bajo_meta','mean')).reindex(DIAS).dropna(subset=['Noches'])

if modulo.startswith('1'):
    st.header('01 / Conocer la información')
    st.markdown('**Pregunta de decisión:** ¿En qué días y periodos se presentan las mayores irregularidades de duración del sueño y qué hábitos conviene priorizar?')
    st.write('El objetivo es identificar patrones mediante estadística descriptiva, inferencia y agrupamiento. La duración medida y las fechas permiten comparar días y estudiar cambios entre noches consecutivas, pero no medir directamente la calidad fisiológica del descanso.')
    st.subheader('Origen y cobertura')
    st.write('Fuente declarada: registros personales de Huawei Band 10, transcritos del código original. Las fechas ausentes se distinguen según exista o no una explicación documentada.')
    cobertura=df.estado.value_counts().rename_axis('Estado').reset_index(name='Fechas')
    graf(px.bar(cobertura,x='Estado',y='Fechas',text_auto=True))
    st.dataframe(pd.DataFrame([('fecha','Temporal','Registro/calendario'),('horas','Cuantitativa continua','Duración registrada'),('dia, tipo','Cualitativa nominal','Fecha'),('anterior, variacion','Cuantitativa continua','Pares consecutivos'),('estado, id','Cualitativa nominal','Control de calidad')],columns=['Variable','Tipo','Origen']),hide_index=True)
    st.subheader('Protocolo ético')
    st.write('Usar códigos sin nombres, conservar el original, identificar imputaciones, limitar el acceso y publicar únicamente con consentimiento. Las fechas también pueden revelar hábitos personales. No se generan puntajes ni fases de sueño artificiales.')
    st.dataframe(df[['id','fecha','horas','estado']],hide_index=True)
    st.download_button('Descargar registros originales del periodo',df.to_csv(index=False).encode('utf-8'),'registros.csv','text/csv')

elif modulo.startswith('2'):
    st.header('02 / Explorar el comportamiento')
    a,b,c,d=st.columns(4)
    a.metric('Media',f'{x.mean():.2f} h'); b.metric('Mediana',f'{x.median():.2f} h'); c.metric('Desviación estándar',f'{x.std():.2f} h'); d.metric('Rango',f'{x.max()-x.min():.2f} h')
    st.write(f'La duración habitual es {x.median():.2f} h (mediana); la desviación estándar de {x.std():.2f} h expresa la dispersión alrededor de la media. El rango refleja la distancia entre los extremos.')
    fig=px.line(df,x='fecha',y='horas',markers=True,title='Evolución temporal (sin unir fechas ausentes)'); fig.update_traces(connectgaps=False); fig.add_hline(y=meta,line_dash='dash',annotation_text='Meta'); graf(fig)
    a,b=st.columns(2)
    with a: graf(px.histogram(obs,x='horas',nbins=15,title='Distribución de duración'))
    with b: graf(px.box(obs,x='tipo',y='horas',points='all',title='Comparación por tipo de día'))
    st.write(f'El histograma muestra frecuencias; las cajas permiten comparar medianas y dispersión. Tukey: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}; límites [{lo:.2f}, {hi:.2f}] h.')
    st.dataframe(obs.loc[obs.atipico,['fecha','dia','horas']],hide_index=True)
    st.caption('Un valor atípico puede ser real o una medición parcial. No se elimina automáticamente.')
    dias=resumen_dias(); graf(px.bar(dias.reset_index(),x='dia',y='Bajo_meta',hover_data=['Noches'],title='Proporción de noches bajo la meta por día').update_yaxes(tickformat='.0%'))
    st.dataframe(dias.style.format({'Media':'{:.2f}','Mediana':'{:.2f}','Desviacion':'{:.2f}','Bajo_meta':'{:.1%}'}))
    peor=dias.Bajo_meta.idxmax(); st.write(f'Prioridad exploratoria: revisar la rutina de {peor.lower()}, con {dias.loc[peor,"Bajo_meta"]:.1%} bajo la meta (n={int(dias.loc[peor,"Noches"])}). Considerar el tamaño de muestra antes de generalizar.')

elif modulo.startswith('3'):
    st.header('03 / Evaluar la preparación de datos')
    st.write('La imputación por mediana es resistente a extremos; el capping limita su influencia sin eliminar filas; Z-Score permite comparar variables en unidades de desviación estándar. Se aplican a una copia, no al historial original.')
    imputar=st.checkbox('Imputar fechas identificadas sin reloj',True)
    acotar=st.checkbox('Aplicar capping con límites de Tukey',True)
    limpio=df.copy(); limpio['procesado']=limpio.horas
    mask=limpio.estado.eq('Sin reloj identificado') & imputar
    limpio.loc[mask,'procesado']=x.median()
    if acotar: limpio['procesado']=limpio.procesado.clip(lo,hi)
    limpio['imputado']=mask
    limpio['acotado']=limpio.horas.notna() & limpio.procesado.ne(limpio.horas)
    valido=limpio.procesado.notna(); limpio.loc[valido,'z_score']=StandardScaler().fit_transform(limpio.loc[valido,['procesado']]).ravel()
    y=limpio.procesado.dropna()
    tabla=pd.DataFrame({'Original':[len(x),df.horas.isna().sum(),x.mean(),x.median(),x.std(),x.min(),x.max()],'Procesado':[len(y),limpio.procesado.isna().sum(),y.mean(),y.median(),y.std(),y.min(),y.max()]},index=['Mediciones disponibles','Faltantes','Media','Mediana','Desviación','Mínimo','Máximo'])
    st.dataframe(tabla.round(3)); fig=go.Figure([go.Box(y=x,name='Original'),go.Box(y=y,name='Procesado')]); graf(fig)
    st.write(f'La media cambia {y.mean()-x.mean():+.2f} h y la desviación {y.std()-x.std():+.2f} h. Se imputaron {mask.sum()} fechas y se acotaron {limpio.acotado.sum()} mediciones.')
    st.caption('Las fechas sin explicación permanecen vacías. Las imputaciones no son observaciones reales y no se usan para inferencia ni agrupamiento.')
    st.dataframe(limpio[['fecha','horas','procesado','imputado','acotado','z_score']],hide_index=True)
    st.download_button('Descargar copia procesada',limpio.to_csv(index=False).encode('utf-8'),'procesado.csv','text/csv')

elif modulo.startswith('4'):
    st.header('04 / Contrastar hipótesis')
    st.subheader('Prueba t: entre semana frente a fin de semana')
    st.write('H₀: las medias de duración son iguales. H₁: las medias son diferentes. Nivel de significancia: 0.05.')
    g=obs.loc[obs.tipo.eq('Fin de semana'),'horas']; h=obs.loc[obs.tipo.eq('Entre semana'),'horas']
    if min(len(g),len(h))>=3 and g.var()+h.var()>0:
        lev=stats.levene(g,h,center='median').pvalue
        normal=[stats.shapiro(v).pvalue for v in [g,h]]
        igual=bool(lev>=.05)
        t,p=stats.ttest_ind(g,h,equal_var=igual)
        va,vb=g.var(ddof=1),h.var(ddof=1); na,nb=len(g),len(h)
        if igual:
            gl=na+nb-2; se=np.sqrt(((na-1)*va+(nb-1)*vb)/gl*(1/na+1/nb))
        else:
            A,B=va/na,vb/nb; se=np.sqrt(A+B); gl=(A+B)**2/(A*A/(na-1)+B*B/(nb-1))
        dif=g.mean()-h.mean(); margen=stats.t.ppf(.975,gl)*se
        st.write(f'Fin de semana: {g.mean():.2f} h (n={na}); entre semana: {h.mean():.2f} h (n={nb}).')
        st.write(f'Shapiro-Wilk: p={normal[0]:.4f} y {normal[1]:.4f}; Levene: p={lev:.4f}. Se utiliza '+('t de Student con varianzas iguales.' if igual else 't de Welch por evidencia de varianzas distintas.'))
        st.write(f't={t:.3f}; p={p:.4g}; diferencia={dif:+.2f} h; IC 95% [{dif-margen:.2f}, {dif+margen:.2f}] h.')
        st.write('Se rechaza H₀.' if p<.05 else 'No se rechaza H₀; no hay evidencia suficiente de una diferencia.')
        if min(normal)<.05: st.warning('Hay evidencia de desviación de normalidad; interpretar con cautela.')
        graf(px.box(obs,x='tipo',y='horas',points='all'))
    else: st.info('Se necesitan más observaciones y variabilidad en ambos grupos.')
    st.subheader('Regresión: duración de noches consecutivas')
    st.write('H₀: pendiente igual a cero. H₁: pendiente distinta de cero.')
    if len(pares)>=4 and pares.anterior.nunique()>1 and pares.horas.nunique()>1:
        r=stats.linregress(pares.anterior,pares.horas); pear=stats.pearsonr(pares.anterior,pares.horas)
        pred=r.intercept+r.slope*pares.anterior; resid=pares.horas-pred
        fig=px.scatter(pares,x='anterior',y='horas',hover_data=['fecha'],labels={'anterior':'Noche anterior (h)','horas':'Noche siguiente (h)'})
        xx=np.array([pares.anterior.min(),pares.anterior.max()]); fig.add_scatter(x=xx,y=r.intercept+r.slope*xx,mode='lines',name='Regresión'); graf(fig)
        st.write(f'n={len(pares)}; ecuación Y={r.intercept:.3f} {r.slope:+.3f}X; Pearson r={pear.statistic:.3f}; R²={r.rvalue**2:.3f}; p={r.pvalue:.4g}.')
        st.write('Se rechaza H₀ de pendiente nula.' if r.pvalue<.05 else 'No se rechaza H₀ de pendiente nula.')
        st.write(f'Normalidad de residuos (Shapiro): p={stats.shapiro(resid).pvalue:.4f}. Revisar linealidad y varianza constante en el gráfico de residuos.')
        fig=px.scatter(x=pred,y=resid,labels={'x':'Valores ajustados','y':'Residuos'}); fig.add_hline(y=0); graf(fig)
    else: st.info('No hay suficientes pares consecutivos con variabilidad.')
    st.warning('Las noches pertenecen a una misma persona y pueden tener dependencia temporal; los pares pueden solaparse. Los valores p e intervalos clásicos son exploratorios, no garantizan inferencia válida. La correlación no implica causalidad. No se usan fechas imputadas.')

elif modulo.startswith('5'):
    st.header('05 / Identificar patrones de descanso')
    st.write('K-means agrupa noches medidas usando duración y cambio absoluto respecto a la noche anterior. Ambas variables se estandarizan para evitar diferencias de escala.')
    cols=['horas','variacion']; datos=pares.copy()
    if len(datos)<4 or datos[cols].drop_duplicates().shape[0]<3:
        st.info('Amplía el periodo para obtener suficientes pares consecutivos.'); st.stop()
    scaler=StandardScaler(); X=scaler.fit_transform(datos[cols]); modelos={}; scores={}
    for k in range(2,min(6,len(X)-1,datos[cols].drop_duplicates().shape[0])+1):
        modelo=KMeans(n_clusters=k,random_state=42,n_init=10).fit(X)
        if 1<len(np.unique(modelo.labels_))<len(X):
            modelos[k]=modelo; scores[k]=silhouette_score(X,modelo.labels_)
    if not scores: st.info('No se encontraron agrupamientos válidos.'); st.stop()
    mejor=max(scores,key=scores.get); modelo=modelos[mejor]
    graf(px.bar(x=list(scores),y=list(scores.values()),labels={'x':'Número de grupos k','y':'Silueta'},title='Selección de k por silueta'))
    st.write(f'Se selecciona k={mejor} por obtener la mayor silueta ({scores[mejor]:.3f}) entre las alternativas evaluadas. Un valor más cercano a 1 indica mayor separación.')
    centros=scaler.inverse_transform(modelo.cluster_centers_); nombres={}; acciones={}
    for i,(dur,var) in enumerate(centros):
        nivel='Duración bajo meta' if dur<meta else 'Duración sobre meta'
        regular='Mayor variación' if var>datos.variacion.median() else 'Menor variación'
        nombres[i]=f'G{i+1}: {nivel} / {regular}'
        acciones[i]=('Reservar más tiempo para dormir' if dur<meta else 'Conservar el tiempo de descanso') + (' y revisar cambios entre noches.' if var>datos.variacion.median() else ' y mantener una rutina constante.')
    datos['segmento']=pd.Series(modelo.labels_,index=datos.index).map(nombres)
    fig=px.scatter(datos,x='horas',y='variacion',color='segmento',hover_data=['fecha'],labels={'horas':'Duración (h)','variacion':'Cambio absoluto (h)'})
    fig.add_scatter(x=centros[:,0],y=centros[:,1],mode='markers',marker=dict(symbol='x',size=15,color='black'),name='Centroides'); graf(fig)
    tabla=pd.DataFrame([{'Segmento':nombres[i],'Noches':int((modelo.labels_==i).sum()),'Duración media':dur,'Variación media':var,'Acción':acciones[i]} for i,(dur,var) in enumerate(centros)])
    st.dataframe(tabla.round(2),hide_index=True)
    st.caption('Los segmentos describen patrones matemáticos, no estados clínicos. La meta personal afecta los nombres, no el ajuste del modelo.')

else:
    st.header('06 / Convertir resultados en decisiones')
    dias=resumen_dias(); peor=dias.Bajo_meta.idxmax(); n=int(dias.loc[peor,'Noches'])
    st.subheader('Hallazgos del periodo seleccionado')
    st.write(f'De {len(obs)} noches medidas, {obs.bajo_meta.sum()} quedaron bajo la meta de {meta:.1f} h ({obs.bajo_meta.mean():.1%}). La mediana fue {x.median():.2f} h y se detectaron {obs.atipico.sum()} valores atípicos.')
    graf(px.bar(dias.reset_index(),x='dia',y='Bajo_meta',hover_data=['Noches'],title='Días prioritarios').update_yaxes(tickformat='.0%'))
    st.subheader('Recomendación sustentada')
    if obs.bajo_meta.any(): st.write(f'Revisar primero la rutina de {peor.lower()}, donde {dias.loc[peor,"Bajo_meta"]:.1%} de las noches quedaron bajo la meta (n={n}). Registrar horarios y actividades durante las próximas semanas para investigar posibles causas.')
    else: st.write('Mantener la rutina y continuar registrando el descanso: ninguna medición del periodo quedó bajo la meta seleccionada.')
    st.write(f'La cobertura es {len(obs)/len(df):.1%}. Mejorar la continuidad del registro y verificar las mediciones extremas antes de atribuir cambios a hábitos específicos.')
    if len(pares): st.write(f'En {len(pares)} pares consecutivos, el cambio absoluto mediano fue {pares.variacion.median():.2f} h. Usar este indicador para comparar la regularidad en periodos futuros.')
    st.caption('Consultar los módulos 4 y 5 para valorar la evidencia inferencial y las acciones específicas de cada segmento. No se puede determinar calidad clínica, causas ni recuperación física con la duración sola.')

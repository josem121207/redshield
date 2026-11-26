"""
RedShield - Descubrir redes de riesgo ocultas (Cajathon Trujillo, Eje 3)
Ejecutar con:  python -m streamlit run app.py
Todos los datos son SINTÉTICOS (no hay personas reales).

Principio: el sistema NO acusa a nadie. Un porcentaje alto significa
"conviene revisar esto primero", no "esta persona cometió fraude".
"""
import itertools
import random
import re
from datetime import datetime, timedelta

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="RedShield", page_icon="🛡️", layout="wide")

CALLES = ["Av. Larco", "Jr. Pizarro", "Av. España", "Calle Los Pinos",
          "Av. América", "Jr. Bolívar", "Calle Las Flores", "Av. Mansiche"]
DISTRITOS = ["Trujillo", "La Esperanza", "El Porvenir", "Víctor Larco", "Huanchaco"]


# ---------------------------------------------------------------- 1. DATOS
def generar_datos(seed=7):
    """Solicitudes sintéticas: casos normales + vínculos inusuales + una familia legítima."""
    rnd = random.Random(seed)
    base = datetime(2026, 11, 1, 8, 0)
    pool_tel = rnd.sample(range(10_000_000, 99_999_999), 1500)
    cnt = {"p": 0, "d": 0, "a": 0, "s": 0}
    sols, refs = [], []

    def pid():
        cnt["p"] += 1
        return f"P{cnt['p']:03d}"

    def dev():
        cnt["d"] += 1
        return f"DEV-{cnt['d']:04d}"

    def tel():
        return f"9{pool_tel.pop()}"

    def adr():
        cnt["a"] += 1
        return f"{rnd.choice(CALLES)} {100 + cnt['a']}, {rnd.choice(DISTRITOS)}"

    def fecha(h0, h1):
        return base + timedelta(hours=rnd.uniform(h0, h1))

    def sol(p, d, t, a, f):
        cnt["s"] += 1
        sols.append(dict(id_solicitud=f"S{cnt['s']:04d}", id_persona=p, fecha=f,
                         monto=rnd.randrange(1000, 30000, 500),
                         dispositivo=d, telefono=t, direccion=a))

    normales = []
    for _ in range(230):
        p = pid()
        normales.append(p)
        sol(p, dev(), tel(), adr(), fecha(0, 720))

    for _ in range(20):  # familias: comparten solo la dirección
        a = adr()
        for p in [pid() for _ in range(rnd.randint(2, 4))]:
            sol(p, dev(), tel(), a, fecha(0, 720))

    for _ in range(40):
        x, y = rnd.sample(normales, 2)
        refs.append((x, y))

    # Patrón A: 1 dispositivo en solicitudes de 6 personas en ~40 horas
    d = dev()
    for _ in range(6):
        sol(pid(), d, tel(), adr(), fecha(100, 138))

    # Patrón B: 1 teléfono de contacto compartido por 5 personas + referencias en cadena
    t = tel()
    ids = [pid() for _ in range(5)]
    for p in ids:
        sol(p, dev(), t, adr(), fecha(300, 340))
    refs += [(ids[i], ids[i + 1]) for i in range(4)]

    # Patrón C: 2 dispositivos unidos por una persona "puente", dirección compartida, ráfaga
    d1, d2 = dev(), dev()
    ids = [pid() for _ in range(7)]
    a_comun = adr()
    for i, p in enumerate(ids):
        sol(p, d1 if i < 4 else d2, tel(), a_comun if i < 2 else adr(), fecha(500, 550))
    sol(ids[3], d2, tel(), adr(), fecha(500, 550))
    refs += [(ids[0], ids[2]), (ids[2], ids[4]), (ids[4], ids[6]), (ids[1], ids[5])]

    # Patrón E: 3 personas con el mismo dispositivo, repartidas en 10 días
    d = dev()
    for _ in range(3):
        sol(pid(), d, tel(), adr(), fecha(200, 440))

    # Patrón D: familia de 4 (misma dirección, se refieren entre sí) -> relación legítima
    a = adr()
    ids = [pid() for _ in range(4)]
    for p in ids:
        sol(p, dev(), tel(), a, fecha(60, 300))
    refs += [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[3])]

    # Patrón F: red grande = 2 grupos unidos por una sola persona "puente" (se separa con comunidades)
    dA, dB = dev(), dev()
    gA = [pid() for _ in range(6)]
    gB = [pid() for _ in range(6)]
    for p in gA:
        sol(p, dA, tel(), adr(), fecha(600, 650))
    for p in gB:
        sol(p, dB, tel(), adr(), fecha(660, 700))
    sol(gA[0], dB, tel(), adr(), fecha(660, 700))

    return pd.DataFrame(sols), refs


# ------------------------------------------------------------ 2. GRAFO Y SEÑALES
ETQ = {"personas": "personas vinculadas", "solicitudes": "solicitudes",
       "max_dev": "personas por dispositivo", "max_tel": "personas por teléfono",
       "max_dir": "personas por dirección", "ventana_h": "horas entre primera y última solicitud",
       "refs": "referencias cruzadas", "densidad": "densidad de la red",
       "grado_max": "conexiones del nodo más conectado", "puentes": "nodos de enlace"}
TIPO = {"dispositivo": "Dispositivo", "telefono": "Teléfono", "direccion": "Dirección"}

def personas_de(G, nodo):
    return sum(1 for x in G.neighbors(nodo) if G.nodes[x]["tipo"] == "persona")


def evaluar(f):
    """Cada señal trae: qué se observó, cuántos puntos aporta y una explicación legítima posible."""
    s = []
    if f["max_dev"] >= 3:
        s.append((f"Un mismo dispositivo aparece en solicitudes de {f['max_dev']} personas distintas", 40,
                  "Equipo de una familia, de un negocio o de un asesor que ayuda a varios clientes"))
    elif f["max_dev"] == 2:
        s.append(("Un dispositivo aparece en solicitudes de 2 personas", 15,
                  "Pareja o familiares que comparten un celular o computadora"))
    if f["max_tel"] >= 3:
        s.append((f"Un mismo teléfono de contacto aparece en {f['max_tel']} solicitantes distintos", 30,
                  "Teléfono de un hogar o de un negocio familiar usado como contacto común"))
    elif f["max_tel"] == 2:
        s.append(("Un teléfono de contacto aparece en 2 solicitantes", 10,
                  "Familiares que usan el mismo número"))
    if f["solicitudes"] >= 4 and f["ventana_h"] <= 72 and (f["max_dev"] >= 2 or f["max_tel"] >= 2):
        s.append((f"{f['solicitudes']} solicitudes vinculadas en solo {f['ventana_h']:.0f} horas", 20,
                  "Campaña de créditos o evento que genera varias solicitudes a la vez"))
    if f["max_dir"] >= 2:
        s.append((f"Dirección compartida por {f['max_dir']} personas", 5,
                  "Personas que viven en la misma vivienda (muy común en familias)"))
    if f["refs"] >= 3:
        s.append((f"{f['refs']} referencias cruzadas entre los solicitantes", 10,
                  "Familiares, socios o compañeros que se dan referencias con normalidad"))
    return s


@st.cache_resource
def preparar():
    sols, refs = generar_datos()
    G = nx.Graph()
    for r in sols.itertuples():
        grupo = [(f"persona:{r.id_persona}", "persona", r.id_persona),
                 (f"dispositivo:{r.dispositivo}", "dispositivo", r.dispositivo),
                 (f"telefono:{r.telefono}", "telefono", r.telefono),
                 (f"direccion:{r.direccion}", "direccion", r.direccion)]
        for n, t, v in grupo:
            G.add_node(n, tipo=t, valor=v)
        for n, _, _ in grupo[1:]:
            G.add_edge(grupo[0][0], n, rel="usa")
    for a, b in refs:
        G.add_edge(f"persona:{a}", f"persona:{b}", rel="ref")

    filas, nodos = [], {}
    grupos = []
    for comp in nx.connected_components(G):
        n_pers = sum(1 for n in comp if G.nodes[n]["tipo"] == "persona")
        if n_pers >= 10:  # red grande: se divide en comunidades (algoritmo de Louvain)
            P = nx.Graph()  # red de personas: se conectan si comparten un elemento o se referencian
            for n in comp:
                if G.nodes[n]["tipo"] != "persona":
                    for a, b in itertools.combinations(list(G.neighbors(n)), 2):
                        P.add_edge(a, b, weight=P.get_edge_data(a, b, {}).get("weight", 0) + 1)
            for a, b, d in G.subgraph(comp).edges(data=True):
                if d["rel"] == "ref":
                    P.add_edge(a, b, weight=P.get_edge_data(a, b, {}).get("weight", 0) + 1)
            for c in nx.community.louvain_communities(P, weight="weight", seed=0):
                extra = {x for q in c for x in G.neighbors(q) if G.nodes[x]["tipo"] != "persona"}
                grupos.append((set(c) | extra, True))
        else:
            grupos.append((set(comp), False))
    for comp, es_sub in grupos:
        pers = [n for n in comp if G.nodes[n]["tipo"] == "persona"]
        if len(pers) < 2:
            continue
        ids = [G.nodes[n]["valor"] for n in pers]
        sub = sols[sols.id_persona.isin(ids)]

        def maxp(tipo):
            v = [sum(1 for x in G.neighbors(n) if x in comp) for n in comp if G.nodes[n]["tipo"] == tipo]
            return max(v) if v else 0

        H = G.subgraph(comp)
        f = dict(personas=len(ids), solicitudes=len(sub), max_dev=maxp("dispositivo"),
                 max_tel=maxp("telefono"), max_dir=maxp("direccion"),
                 ventana_h=(sub.fecha.max() - sub.fecha.min()).total_seconds() / 3600,
                 refs=sum(1 for _, _, d in H.edges(data=True) if d["rel"] == "ref"),
                 densidad=round(nx.density(H), 3), grado_max=max(d for _, d in H.degree()),
                 puentes=len(list(nx.articulation_points(H))),
                 monto=int(sub.monto.sum()), ids=ids)
        f["senales"] = evaluar(f)
        f["origen"] = "Subgrupo (comunidad)" if es_sub else "Red conectada"
        f["base"] = sum(x[1] for x in f["senales"])
        filas.append(f)
        nodos[len(filas) - 1] = list(comp)

    df = pd.DataFrame(filas)

    # Isolation Forest: mide qué tan poco se parece cada caso al resto
    cols = list(ETQ)  # incluye métricas de la estructura de la red, no solo conteos
    modelo = IsolationForest(n_estimators=200, contamination=0.1, random_state=0).fit(df[cols])
    raw = -modelo.score_samples(df[cols])
    df["atipico_ia"] = modelo.predict(df[cols]) == -1
    norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
    df["ia"] = (norm * 15).round().astype(int)
    for i in df.index:
        if df.at[i, "base"] > 0 and df.at[i, "ia"] >= 5:
            df.at[i, "senales"] = df.at[i, "senales"] + [
                ("Combinación poco habitual frente al resto de casos (IA: Isolation Forest)", int(df.at[i, "ia"]),
                 "Ser poco habitual no implica irregularidad: solo indica que conviene mirarlo")]
    df["prioridad"] = (df.base + df.ia.where(df.base > 0, 0)).clip(upper=100).astype(int)

    df = df.sort_values("prioridad", ascending=False).reset_index()
    df["cluster"] = [f"C-{i + 1:02d}" for i in range(len(df))]
    df["resumen"] = df.senales.map(lambda s: "; ".join(x[0] for x in s[:2]) if s else "Sin señales relevantes")
    nodos_por_cluster = {r["cluster"]: nodos[r["index"]] for _, r in df.iterrows()}
    persona_a_cluster = {p: r["cluster"] for _, r in df.iterrows() for p in r["ids"]}
    prio = df.set_index("cluster").prioridad

    # Tabla A: elementos (dispositivo/teléfono/dirección) usados por varias personas
    filas_e = []
    for n, d in G.nodes(data=True):
        if d["tipo"] == "persona" or personas_de(G, n) < 2:
            continue
        s = sols[sols[d["tipo"]] == d["valor"]]
        cids = [persona_a_cluster[G.nodes[x]["valor"]] for x in G.neighbors(n)
                if G.nodes[x]["valor"] in persona_a_cluster]
        if not cids:
            continue
        cid = max(set(cids), key=cids.count)
        valor = mask_tel(d["valor"]) if d["tipo"] == "telefono" else \
            mask_dir(d["valor"]) if d["tipo"] == "direccion" else d["valor"]
        filas_e.append({"Tipo": TIPO[d["tipo"]], "Elemento": valor, "Personas": personas_de(G, n),
                        "Solicitudes": len(s),
                        "Horas entre solicitudes": round((s.fecha.max() - s.fecha.min()).total_seconds() / 3600),
                        "Caso": cid, "Prioridad del caso": int(prio[cid])})
    ent = pd.DataFrame(filas_e)

    # Tabla B: posición de cada persona en la red (conexiones directas e indirectas)
    filas_p = []
    for c, nl in nodos_por_cluster.items():
        H = G.subgraph(nl)
        hubs = [n for n in nl if G.nodes[n]["tipo"] != "persona" and personas_de(G, n) >= 3]
        enlaces, cent = set(nx.articulation_points(H)), nx.betweenness_centrality(H)
        total = sum(1 for n in nl if G.nodes[n]["tipo"] == "persona")
        for n in nl:
            if G.nodes[n]["tipo"] != "persona":
                continue
            comp_ = [x for x in H.neighbors(n) if G.nodes[x]["tipo"] != "persona" and personas_de(G, x) >= 2]
            directas = {x for x in H.neighbors(n) if G.nodes[x]["tipo"] == "persona"}
            for x in comp_:
                directas |= set(H.neighbors(x))
            directas.discard(n)
            saltos = min((nx.shortest_path_length(H, n, h) for h in hubs), default=0)
            filas_p.append({"Persona": G.nodes[n]["valor"], "Caso": c, "Prioridad del caso": int(prio[c]),
                            "Elementos compartidos": len(comp_), "Conexiones directas": len(directas),
                            "Conexiones indirectas": total - 1 - len(directas),
                            "Nodo de enlace": "Sí" if n in enlaces else "No",
                            "Centralidad (%)": round(cent[n] * 100),
                            "Saltos al elemento más compartido": saltos})
    per = pd.DataFrame(filas_p)
    return sols, G, df, nodos_por_cluster, persona_a_cluster, ent, per


# ---------------------------------------------------------------- 3. UTILIDADES
def mask_tel(t):
    return f"{t[0]}****{t[-3:]}"


def mask_dir(a):
    return re.sub(r"\d+", "***", a)


def vista(df):
    v = df.copy()
    v["telefono"] = v.telefono.map(mask_tel)
    v["direccion"] = v.direccion.map(mask_dir)
    v["fecha"] = v.fecha.dt.strftime("%d/%m %H:%M")
    return v


OPCIONES = ('{"physics":{"solver":"forceAtlas2Based","forceAtlas2Based":{"gravitationalConstant":-70,'
            '"springLength":120},"stabilization":{"iterations":150}},"interaction":{"hover":true}}')
LEYENDA = ('<div style="display:flex;gap:14px;flex-wrap:wrap;font-size:.9rem;color:#4b5d7a;margin:6px 0">'
           '<span>🔵 Persona</span><span>🟥 Dispositivo</span><span>🔺 Teléfono</span><span>💎 Dirección</span>'
           '<span>┅ Referencia entre personas</span><span>● Más grande = más personas lo comparten</span></div>')


def dibujar(G, nodos, principal=True):
    if principal:  # oculta elementos usados por una sola persona: deja solo lo que conecta
        nodos = [n for n in nodos if G.nodes[n]["tipo"] == "persona" or personas_de(G, n) >= 2]
    net = Network(height="560px", width="100%", bgcolor="#fbfdff", font_color="#2d3a55",
                  cdn_resources="in_line")
    net.set_options(OPCIONES)
    estilo = {"persona": ("#9dc0f9", "dot"), "dispositivo": ("#f7b4b4", "square"),
              "telefono": ("#fcdca0", "triangle"), "direccion": ("#b5e6c8", "diamond")}
    for n in nodos:
        t, v = G.nodes[n]["tipo"], G.nodes[n]["valor"]
        etiqueta = mask_tel(v) if t == "telefono" else mask_dir(v).split(",")[0] if t == "direccion" else v
        k = personas_de(G, n) if t != "persona" else 0
        net.add_node(n, label=etiqueta, color=estilo[t][0], shape=estilo[t][1],
                     size=14 if t == "persona" else 14 + 7 * k, borderWidth=4 if k >= 3 else 1.5,
                     font={"size": 15 if k >= 3 else 12},
                     title=f"{t}: {etiqueta} ({k} personas)" if t != "persona" else f"persona: {v}")
    for u, v, d in G.subgraph(nodos).edges(data=True):
        grande = d["rel"] == "usa" and max(personas_de(G, u) if G.nodes[u]["tipo"] != "persona" else 0,
                                           personas_de(G, v) if G.nodes[v]["tipo"] != "persona" else 0) >= 3
        net.add_edge(u, v, dashes=(d["rel"] == "ref"), width=3 if grande else 1.5,
                     color="#b9a4f0" if d["rel"] == "ref" else "#c3cfe4")
    components.html(net.generate_html(), height=580)


# ---------------------------------------------------------------- 4. PANEL
sols, G, df, nodos_por_cluster, persona_a_cluster, ent, per = preparar()
for k in ("decisiones", "notas"):
    if k not in st.session_state:
        st.session_state[k] = {}
dec, notas = st.session_state.decisiones, st.session_state.notas
por_cluster = df.set_index("cluster")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root {
  --rs-ink:#172b4d; --rs-muted:#61718b; --rs-blue:#315fbd;
  --rs-line:#e4eaf3; --rs-bg:#f5f7fb; --rs-card:#ffffff;
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(180deg,#f5f8fd 0%,#f8fafc 55%,#f5f7fb 100%);}
.block-container {padding-top:1.6rem;padding-bottom:3rem;max-width:1500px;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#eef3fb 0%,#f7f9fc 100%);border-right:1px solid #e1e8f2;}
[data-testid="stSidebar"] > div {padding-top:1.6rem;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#42536e;}
.hero {
  background:linear-gradient(115deg,#e7f0ff 0%,#f1edff 55%,#f8f4ff 100%);
  border:1px solid #dce6f5;border-radius:22px;padding:28px 30px;margin:0 0 18px;
  box-shadow:0 8px 28px rgba(35,65,115,.055);
}
.hero-kicker {font-size:.76rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:#5575ad;margin-bottom:8px;}
.hero h1 {margin:0;font-size:2.35rem;line-height:1.15;color:#1d355d;font-weight:800;}
.hero p {color:#526580;margin:9px 0 0;font-size:1.02rem;max-width:900px;line-height:1.6;}
.pasos {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:20px;}
.paso {background:rgba(255,255,255,.78);border:1px solid #e1e8f3;border-radius:15px;padding:14px 16px;color:#42536e;font-size:.9rem;line-height:1.5;}
.paso b {color:#315fbd;display:block;margin-bottom:3px;}
.notice {background:#fff;border:1px solid #e3eaf4;border-left:4px solid #7b9bd5;border-radius:12px;padding:13px 16px;color:#52627b;margin:12px 0 20px;}
.panel {background:#fff;border:1px solid #e4eaf3;border-radius:16px;padding:17px 19px;margin-bottom:12px;color:#33445f;box-shadow:0 3px 14px rgba(30,55,90,.035);}
.pct {font-size:2.45rem;font-weight:800;color:#315fbd;line-height:1.05;letter-spacing:-.04em;}
.section-kicker {font-size:.75rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase;color:#7890b5;margin-bottom:4px;}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e4eaf3;border-radius:15px;padding:15px 17px;box-shadow:0 3px 14px rgba(30,55,90,.035);}
div[data-testid="stMetric"] label {color:#61718b!important;font-weight:600;}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#203a63;font-weight:800;}
.stTabs [data-baseweb="tab-list"] {gap:8px;border-bottom:1px solid #e3eaf4;}
.stTabs [data-baseweb="tab"] {height:48px;background:#edf2f9;border-radius:12px 12px 0 0;padding:0 17px;color:#536783;font-weight:650;}
.stTabs [aria-selected="true"] {background:#fff!important;color:#315fbd!important;border:1px solid #e3eaf4;border-bottom-color:#fff!important;}
.stButton > button, .stDownloadButton > button {border-radius:11px;font-weight:650;min-height:2.65rem;border:1px solid #d8e2f1;}
.stButton > button[kind="primary"] {background:#315fbd;border-color:#315fbd;}
.stTextInput input, .stSelectbox div[data-baseweb="select"], .stTextArea textarea {border-radius:10px;}
[data-testid="stDataFrame"] {border:1px solid #e4eaf3;border-radius:12px;overflow:hidden;}
hr {border-color:#e7edf5;}
.small-muted {font-size:.85rem;color:#71819a;}
@media(max-width:850px){.pasos{grid-template-columns:1fr;}.hero{padding:22px 20px;}.hero h1{font-size:1.9rem;}}
</style>""", unsafe_allow_html=True)
st.markdown("""<div class="hero">
<div class="hero-kicker">Plataforma de análisis de vínculos · Cajathon · Eje 3</div>
<h1>🛡️ RedShield</h1>
<p>Identifica conexiones entre solicitudes de crédito que podrían pasar desapercibidas al revisar cada operación por separado.</p>
<div class="pasos">
<div class="paso"><b>01 · Conectar información</b>Relaciona personas, dispositivos, teléfonos, direcciones y referencias.</div>
<div class="paso"><b>02 · Priorizar la revisión</b>Combina señales configuradas y detección de patrones atípicos para ordenar los casos.</div>
<div class="paso"><b>03 · Revisar con contexto</b>Expone la evidencia y posibles explicaciones legítimas. La decisión siempre es humana.</div>
</div></div>""", unsafe_allow_html=True)
st.markdown('<div class="notice"><b>Uso responsable:</b> la prioridad es un orden sugerido de revisión, no una probabilidad ni una acusación de fraude. Compartir datos puede tener motivos legítimos. Esta demostración trabaja únicamente con información sintética.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🛡️ RedShield")
    st.caption("Panel de análisis de redes")
    st.divider()
    st.markdown("### Caso seleccionado")
    caso = st.selectbox("Selecciona un grupo para explorar", df.cluster,
                        format_func=lambda c: f"{c}  ·  {por_cluster.at[c, 'prioridad']}%")
    st.caption("Abre la pestaña **Detalle del caso** para explorar sus conexiones y registrar la revisión.")
    st.divider()
    st.markdown("### Leyenda del grafo")
    st.markdown("🔵 **Persona**\n\n🟥 **Dispositivo**\n\n🔺 **Teléfono**\n\n💎 **Dirección**")
    st.caption("La línea punteada representa una referencia entre personas.")
    st.divider()
    st.markdown("### Alcance de esta demo")
    st.caption("Datos sintéticos · Sin conexión a sistemas reales · Sin decisiones automatizadas")

tab1, tab_an, tab2, tab3 = st.tabs(["📥 Bandeja de revisión", "🧭 Anomalías", "🔎 Buscador",
                                    "🕸️ Detalle del caso"])


def por_que(r):
    """Explica en qué se aleja un caso de lo habitual (comparado con la mediana de todos)."""
    out = []
    for c, e in ETQ.items():
        raro = r[c] < df[c].quantile(0.1) if c == "ventana_h" else r[c] > df[c].quantile(0.9)
        if raro:
            out.append(f"{e}: {round(float(r[c]), 2):g} (mediana {round(float(df[c].median()), 2):g})")
    return "; ".join(out) or "Combinación poco habitual de varias métricas"


# ---- Pestaña Anomalías: el analista empieza por el dato, no por el caso
with tab_an:
    st.markdown('<div class="section-kicker">Exploración de patrones</div>', unsafe_allow_html=True)
    st.subheader("Anomalías y elementos compartidos")
    st.markdown("Aquí el analista puede **empezar por el dato** (qué se comparte, quién está más conectado, "
                "qué se ve raro) en lugar de revisar caso por caso.")

    st.subheader("1. Elementos compartidos por varias personas")
    ca, cb = st.columns(2)
    tipos = ca.multiselect("Tipo de elemento", list(TIPO.values()), default=["Dispositivo", "Teléfono"])
    minp = cb.slider("Personas distintas (mínimo)", 2, 8, 3)
    e = ent[ent.Tipo.isin(tipos) & (ent.Personas >= minp)].sort_values(
        ["Personas", "Prioridad del caso"], ascending=False)
    st.dataframe(e, hide_index=True, use_container_width=True,
                 column_config={"Prioridad del caso": st.column_config.ProgressColumn(
                     "Prioridad del caso", format="%d%%", min_value=0, max_value=100)})
    st.caption("Una dirección compartida suele ser una familia; por eso pesa menos que un dispositivo o teléfono.")

    st.subheader("2. Personas con más conexiones, directas e indirectas")
    solo_ind = st.checkbox("Mostrar solo personas conectadas de forma indirecta a un elemento compartido "
                           "por 3 o más personas (a través de referencias u otras personas)")
    p = per[per["Saltos al elemento más compartido"] > 1] if solo_ind else per
    p = p.sort_values(["Centralidad (%)", "Conexiones directas"], ascending=False).head(25)
    st.dataframe(p, hide_index=True, use_container_width=True,
                 column_config={"Centralidad (%)": st.column_config.ProgressColumn(
                     "Centralidad (%)", format="%d%%", min_value=0, max_value=100),
                     "Prioridad del caso": st.column_config.ProgressColumn(
                         "Prioridad del caso", format="%d%%", min_value=0, max_value=100)})
    st.caption("Centralidad alta = la persona conecta a muchas otras dentro de la red. Estar conectada a un "
               "elemento compartido no implica irregularidad: indica dónde conviene verificar primero.")

    st.subheader("3. Casos que la IA ve como atípicos")
    at = df[df.atipico_ia]
    if at.empty:
        st.write("La IA no marca casos atípicos.")
    else:
        st.dataframe(pd.DataFrame({
            "Caso": at.cluster,
            "Prioridad": at.prioridad.map(lambda x: f"{x}%"),
            "¿Lo cubren las reglas?": at.base.map(
                lambda b: "Sí" if b >= 30 else "⚠️ Poco: posible modalidad nueva o relación inusual"),
            "Qué lo hace atípico": at.apply(por_que, axis=1)}),
            hide_index=True, use_container_width=True)
        st.caption("La IA no usa reglas fijas: compara la forma de cada red con el resto. Sirve para no depender "
                   "solo de las modalidades ya conocidas. Un caso atípico puede ser legítimo: el analista decide.")

# ---- Pestaña 1: bandeja
with tab1:
    st.markdown('<div class="section-kicker">Centro de control</div>', unsafe_allow_html=True)
    st.subheader("Bandeja de revisión")
    st.caption("Ordena los grupos, identifica los que requieren atención y consulta su estado.")
    f1, f2 = st.columns([1, 1])
    umbral = f1.slider("Prioridad mínima (%)", 0, 100, 25, step=5)
    estado_filtro = f2.selectbox("Estado de revisión", ["Todos", "Pendiente", "En investigación",
                                                         "Relación legítima", "Sin hallazgos"])
    tabla = df[df.prioridad >= umbral].copy()
    tabla["Decisión"] = tabla.cluster.map(lambda c: dec.get(c, "Pendiente"))
    if estado_filtro != "Todos":
        tabla = tabla[tabla["Decisión"] == estado_filtro]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grupos analizados", len(df))
    c2.metric("Casos por revisar", len(tabla))
    c3.metric("Solicitudes involucradas", int(tabla.solicitudes.sum()))
    c4.metric("Personas vinculadas", int(tabla.personas.sum()))

    st.markdown("#### ⭐ Casos destacados")
    top = tabla.head(3)
    for col, (_, r) in zip(st.columns(max(len(top), 1)), top.iterrows()):
        col.markdown(f'<div class="panel"><div class="pct">{r.prioridad}%</div>'
                     f'<b>Caso {r.cluster}</b> · {r.personas} personas<br>'
                     f'<span style="color:#5b6b88">{r.resumen}</span></div>', unsafe_allow_html=True)

    st.markdown("#### Todos los grupos que coinciden con los filtros")
    st.dataframe(
        tabla[["cluster", "origen", "prioridad", "personas", "solicitudes", "monto", "resumen", "Decisión"]]
        .rename(columns={"cluster": "Caso", "prioridad": "Prioridad de revisión", "personas": "Personas",
                         "solicitudes": "Solicitudes", "monto": "Monto (S/)",
                         "resumen": "Señales observadas", "origen": "Origen"}),
        column_config={"Prioridad de revisión": st.column_config.ProgressColumn(
            "Prioridad de revisión", format="%d%%", min_value=0, max_value=100)},
        hide_index=True, use_container_width=True)
    st.caption("Los grupos con prioridad baja también pueden ser relaciones normales (por ejemplo, familias que comparten dirección). Se muestran para facilitar su validación, no para señalarlos.")
    if not tabla.empty:
        st.download_button("⬇️ Exportar resultados filtrados (CSV)",
                           tabla[["cluster", "origen", "prioridad", "personas", "solicitudes", "monto", "resumen", "Decisión"]]
                           .to_csv(index=False).encode("utf-8"),
                           file_name="redshield_revision.csv", mime="text/csv")

# ---- Pestaña 2: buscador
with tab2:
    st.markdown('<div class="section-kicker">Consulta rápida</div>', unsafe_allow_html=True)
    st.subheader("Buscador de entidades")
    st.caption("Busca un identificador o dato para localizar solicitudes y grupos relacionados.")
    ejemplo = sols[sols.id_persona.isin(df.iloc[0].ids)].dispositivo.iloc[0]
    q = st.text_input("Busca un dispositivo, teléfono, dirección o código de persona",
                      placeholder=f"Ej.: {ejemplo}")
    if q.strip():
        m = sols.astype(str).apply(lambda c: c.str.contains(q.strip(), case=False, regex=False)).any(axis=1)
        res = sols[m]
        if res.empty:
            st.warning("No se encontraron coincidencias.")
        else:
            st.success(f"{len(res)} solicitud(es) y {res.id_persona.nunique()} persona(s) vinculadas a «{q}».")
            for c in sorted({persona_a_cluster[p] for p in res.id_persona if p in persona_a_cluster}):
                st.write(f"➡️ Forma parte del caso **{c}** (prioridad de revisión {por_cluster.at[c, 'prioridad']}%). "
                         "Selecciónalo en la barra lateral para ver el grafo.")
            st.dataframe(vista(res), hide_index=True, use_container_width=True)

# ---- Pestaña 3: detalle (mapa a la izquierda, datos del analista a la derecha)
with tab3:
    st.markdown('<div class="section-kicker">Investigación asistida</div>', unsafe_allow_html=True)
    fila = por_cluster.loc[caso]
    st.subheader(f"Caso {caso}" + (" · subgrupo separado por detección de comunidades"
                                   if fila.origen.startswith("Subgrupo") else ""))
    izq, der = st.columns([2, 1], gap="large")
    detalle = sols[sols.id_persona.isin(fila.ids)].sort_values("fecha")

    with izq:
        principal = st.toggle("Mostrar solo las conexiones principales", value=True)
        dibujar(G, nodos_por_cluster[caso], principal)
        st.markdown(LEYENDA, unsafe_allow_html=True)
        with st.expander("Ver solicitudes del caso"):
            st.dataframe(vista(detalle), hide_index=True, use_container_width=True)
            st.download_button("⬇️ Descargar caso (CSV)", vista(detalle).to_csv(index=False).encode("utf-8"),
                               file_name=f"caso_{caso}.csv", mime="text/csv")
        with st.expander("Posición de cada persona en la red"):
            st.dataframe(per[per.Caso == caso].drop(columns=["Caso", "Prioridad del caso"])
                         .sort_values("Centralidad (%)", ascending=False),
                         hide_index=True, use_container_width=True)

    with der:
        st.markdown(f'<div class="panel"><div class="pct">{fila.prioridad}%</div>prioridad de revisión<br>'
                    f'<span style="color:#5b6b88">{fila.personas} personas · {fila.solicitudes} solicitudes · '
                    f'S/ {fila.monto:,}</span></div>', unsafe_allow_html=True)
        st.markdown("#### Evidencia observada")
        st.caption("Cada señal incluye una explicación alternativa que debe contrastarse.")

        if not fila.senales:
            st.write("No hay señales relevantes en este grupo.")
        for texto, pts, alt in fila.senales:
            st.markdown(f"**{texto}** (+{pts})  \n<span style='color:#5b6b88'>Podría ser: {alt}</span>",
                        unsafe_allow_html=True)
        st.caption("Las señales son indicios, no pruebas: el analista debe verificarlas.")

        st.markdown("#### Registro de revisión")
        st.caption("Documenta qué verificaste y con qué fuente antes de actualizar el estado.")

        notas[caso] = st.text_area("Nota de verificación (qué se comprobó y con qué fuente)",
                                   value=notas.get(caso, ""), key=f"nota_{caso}")
        if st.button("🔍 Requiere investigación", use_container_width=True):
            dec[caso] = "En investigación"
        if st.button("✅ Relación legítima", use_container_width=True):
            dec[caso] = "Relación legítima"
        if st.button("➖ Sin hallazgos", use_container_width=True):
            dec[caso] = "Sin hallazgos"
        st.info(f"Estado actual: **{dec.get(caso, 'Pendiente')}**\n\nEl sistema no bloquea ni rechaza clientes: "
                "toda decisión que afecte a una persona requiere revisión humana.")


st.markdown("---")
st.caption("RedShield · Prototipo demostrativo para Cajathon (Eje 3) · Los resultados requieren validación humana y no deben utilizarse para tomar decisiones crediticias.")

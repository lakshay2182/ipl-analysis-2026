import json
import os
import requests
from requests.utils import requote_uri as quote

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="IPL Insight Hub", page_icon="🏏", layout="wide")

TEAM_SHORT = {"Chennai Super Kings": "CSK", "Mumbai Indians": "MI", "Royal Challengers Bengaluru": "RCB", "Kolkata Knight Riders": "KKR", "Sunrisers Hyderabad": "SRH", "Rajasthan Royals": "RR", "Delhi Capitals": "DC", "Punjab Kings": "PBKS", "Gujarat Titans": "GT", "Lucknow Super Giants": "LSG"}
TEAM_COLORS = {"CSK": "#F9CD05", "MI": "#004BA0", "RCB": "#E31B23", "KKR": "#3A225D", "SRH": "#F26522", "RR": "#EA1A85", "DC": "#17479E", "PBKS": "#D71920", "GT": "#1C2C5B", "LSG": "#00AEEF"}
TEAM_LOGOS = {"CSK": "Chennai Super Kings Logo.svg", "MI": "Mumbai Indians Logo.svg", "RCB": "Royal Challengers Bengaluru Logo.svg", "KKR": "Kolkata Knight Riders Logo.svg", "SRH": "Sunrisers Hyderabad Logo.svg", "RR": "Rajasthan Royals Logo.svg", "DC": "Delhi Capitals Logo.svg", "PBKS": "Punjab Kings Logo.svg", "GT": "Gujarat Titans Logo.svg", "LSG": "Lucknow Super Giants Logo.svg"}
GRAPH_TYPES = ["Line", "Bar", "Histogram", "Histplot", "Scatterplot", "Plotly", "Pie"]
LOCAL_PLAYER_DIR = os.path.join(os.path.dirname(__file__), "player_photos")
LOCAL_TEAM_DIR = os.path.join(os.path.dirname(__file__), "team_logos")
SEASON = 2026
PLAYOFFS_2026 = pd.DataFrame([
    {"Stage": "Qualifier 1", "Date": "26 May 2026", "Venue": "HPCA", "Match": "RCB vs GT", "Winner": "RCB → Final"},
    {"Stage": "Eliminator", "Date": "27 May 2026", "Venue": "MYS", "Match": "SRH vs RR", "Winner": "RR → Qualifier 2"},
    {"Stage": "Qualifier 2", "Date": "29 May 2026", "Venue": "MYS", "Match": "GT vs RR", "Winner": "GT → Final"},
    {"Stage": "Final", "Date": "31 May 2026", "Venue": "NMS", "Match": "RCB vs GT", "Winner": "Final fixture"},
])
VENUE_SHORT_FORMS = {
    "Arun Jaitley Stadium, Delhi": "AJS", "Barsapara Cricket Stadium, Guwahati": "BCS",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Ekana",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam": "ACA-VDCA",
    "Eden Gardens, Kolkata": "Eden", "Himachal Pradesh Cricket Association Stadium, Dharamsala": "HPCA",
    "M Chinnaswamy Stadium, Bengaluru": "MCS", "MA Chidambaram Stadium, Chepauk, Chennai": "Chepauk",
    "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur": "MYS",
    "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh": "MYS",
    "Narendra Modi Stadium, Ahmedabad": "NMS", "Rajiv Gandhi International Stadium, Uppal, Hyderabad": "RGIS",
    "Sawai Mansingh Stadium, Jaipur": "SMS", "Wankhede Stadium, Mumbai": "Wankhede","Shaheed Veer Narayan Singh International Stadium, Raipur": "SVNS", "Punjab Cricket Association IS Bindra Stadium, Mohali": "PCA", "Green Park Stadium, Kanpur": "Green Park",
}


def fallback_image(name):
    return "https://ui-avatars.com/api/?background=0d1b2a&color=ffffff&bold=true&size=256&name=" + quote(name)


@st.cache_data(show_spinner=False)
def local_image(name, category):
    index_path = os.path.join(IMAGE_FOLDER, "image_index.avif")
    if os.path.exists(index_path):
        try:
            with open(index_path, encoding="utf-8") as fh:
                index = json.load(fh)
            entry = index.get(category, {}).get(name)
            image_path = os.path.join(IMAGE_FOLDER, entry["file"]) if entry else None
            if image_path and os.path.exists(image_path):
                return image_path
        except (OSError, ValueError, KeyError):
            pass
    return None

def team_logo(team):
    if os.path.exists(LOCAL_TEAM_DIR):
        avif_path = os.path.join(LOCAL_TEAM_DIR, f"{team}.avif")
        png_path = os.path.join(LOCAL_TEAM_DIR, f"{team}.png")
        svg_path = os.path.join(LOCAL_TEAM_DIR, f"{team}.svg") 
        
        if os.path.exists(avif_path):
            return avif_path
        if os.path.exists(png_path):
            return png_path
        if os.path.exists(svg_path):
            return svg_path

    if 'CUSTOM_TEAM_LOGOS' in globals() and team in CUSTOM_TEAM_LOGOS:
        return CUSTOM_TEAM_LOGOS[team]
        
@st.cache_data(show_spinner=False, ttl=86400)
def player_image(name):
    if os.path.exists(LOCAL_PLAYER_DIR):
        avif_path = os.path.join(LOCAL_PLAYER_DIR, f"{name}.avif")
        png_path = os.path.join(LOCAL_PLAYER_DIR, f"{name}.png")
        
        if os.path.exists(avif_path):
            return avif_path
        if os.path.exists(png_path):
            return png_path

    if 'CUSTOM_PLAYER_PHOTOS' in globals() and name in CUSTOM_PLAYER_PHOTOS:
        return CUSTOM_PLAYER_PHOTOS[name]
        
    return local_image(name, "players") or player_photo(name)


@st.cache_data(show_spinner=False)
def load_data(source, season=SEASON):
    data = pd.read_csv(source)
    data.columns = [str(column).strip() for column in data.columns]

    for column in ["Batting_Team", "Bowling_Team", "Batter", "Bowler", "Wining Team", "Venue", "Match_Name"]:
        if column in data:
            data[column] = data[column].fillna("Unknown").astype(str).str.strip()

    for column in ["Batting_Team", "Bowling_Team", "Wining Team"]:
        if column in data:
            data[column] = data[column].replace(TEAM_SHORT)

    if "Match_Name" in data:
        for full_name, short_name in TEAM_SHORT.items():
            data["Match_Name"] = data["Match_Name"].str.replace(full_name, short_name, regex=False)

    if "Balls_Faced" not in data.columns:
        if "Total_Balls" in data.columns:
            data["Balls_Faced"] = pd.to_numeric(data["Total_Balls"], errors="coerce").fillna(0)
        else:
            data["Balls_Faced"] = 1

    if "Legal_Ball" not in data.columns:
        if "Total_Balls" in data.columns:
            data["Legal_Ball"] = pd.to_numeric(data["Total_Balls"], errors="coerce").fillna(0)
        else:
            data["Legal_Ball"] = pd.to_numeric(data["Balls_Faced"], errors="coerce").fillna(0)

    if "Bowler_Runs_Conceded" not in data.columns:
        data["Bowler_Runs_Conceded"] = pd.to_numeric(data["Total_Runs"] if "Total_Runs" in data.columns else data["Runs"], errors="coerce").fillna(0)

    if "Bowler_Wickets" not in data.columns:
        data["Bowler_Wickets"] = pd.to_numeric(data["Wickets"] if "Wickets" in data.columns else 0, errors="coerce").fillna(0)

    if "Dismissed_Batter" not in data.columns:
        data["Dismissed_Batter"] = ""

    for column in ["Runs", "Extras", "Total_Runs", "Balls_Faced", "Legal_Ball", "Bowler_Runs_Conceded", "Wickets", "Bowler_Wickets", "Boundary", "Innings"]:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)

    if "Date" not in data.columns:
        if "Match_ID" in data.columns:
            match_ids = sorted(pd.Series(data["Match_ID"].dropna().astype(str)).unique())
            date_map = {match_id: pd.Timestamp(f"{season}-03-20") + pd.Timedelta(days=index) for index, match_id in enumerate(match_ids)}
            data["Date"] = data["Match_ID"].astype(str).map(date_map)
        else:
            data["Date"] = pd.Timestamp(f"{season}-03-20")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce").fillna(pd.Timestamp(f"{season}-03-20"))

    if "Season" in data.columns:
        data["Season"] = pd.to_numeric(data["Season"], errors="coerce").fillna(season).astype(int)
        latest_season = data["Season"].max()
        data = data[data["Season"] == latest_season].copy()
    else:
        data["Season"] = season

    if "Innings" in data.columns:
        data["Innings"] = data["Innings"].astype(str).str.extract(r"(\d+)").astype(float).fillna(0)
        data = data[data["Innings"].between(1, 2)].copy()

    if "Wining Team" in data.columns:
        fallback_winners = data.groupby("Match_Name")["Batting_Team"].first()
        data["Wining Team"] = data["Wining Team"].replace({"0": np.nan, "": np.nan, "Unknown": np.nan})
        data["Wining Team"] = data["Wining Team"].fillna(data["Match_Name"].map(fallback_winners))
        data["Wining Team"] = data["Wining Team"].replace(TEAM_SHORT)

    data["Match_Key"] = data["Date"].dt.strftime("%Y-%m-%d") + " | " + data["Match_Name"]
    data["Venue Short"] = data["Venue"].map(VENUE_SHORT_FORMS).fillna(data["Venue"])
    data["Innings_Legal_Balls"] = data.groupby(["Match_Key", "Innings"])["Legal_Ball"].cumsum()
    data = data[data["Innings_Legal_Balls"] <= 120].copy()
    return data.sort_values(["Date", "Match_Key", "Innings"]).reset_index(drop=True)


def player_batting(data):
    table = data.groupby("Batter", as_index=False).agg(
        Team=("Batting_Team", lambda values: values.mode().iat[0]), Runs=("Runs", "sum"),
        Balls=("Balls_Faced", "sum"), Matches=("Match_Key", "nunique"),
        Fours=("Boundary", lambda values: (values == 4).sum()), Sixes=("Boundary", lambda values: (values == 6).sum()),
        Dot_Balls=("Runs", lambda values: (values == 0).sum()),
    )
    dismissed = data["Dismissed_Batter"].dropna().astype(str).str.split("; ").explode()
    table["Dismissals"] = table["Batter"].map(dismissed.value_counts()).fillna(0)
    table["Average"] = np.where(table["Dismissals"] > 0, table["Runs"] / table["Dismissals"], table["Runs"])
    table["Strike Rate"] = np.where(table["Balls"] > 0, 100 * table["Runs"] / table["Balls"], 0)
    high_scores = data.groupby(["Batter", "Match_Key"])["Runs"].sum().groupby("Batter").max()
    table["High Score"] = table["Batter"].map(high_scores).fillna(0)
    return table


def player_bowling(data):
    table = data.groupby("Bowler", as_index=False).agg(**{
        "Team": ("Bowling_Team", lambda values: values.mode().iat[0]),
        "Runs Conceded": ("Bowler_Runs_Conceded", "sum"), "Balls Bowled": ("Legal_Ball", "sum"),
        "Wickets": ("Bowler_Wickets", "sum"), "Matches": ("Match_Key", "nunique"),
        "Dot Balls": ("Runs", lambda values: (values == 0).sum()),
        "Fours Conceded": ("Runs", lambda values: (values == 4).sum()), "Sixes Conceded": ("Runs", lambda values: (values == 6).sum()),
    })
    table["Overs"] = table["Balls Bowled"] / 6
    table["Economy"] = np.where(table["Overs"] > 0, table["Runs Conceded"] / table["Overs"], 0)
    table["Average"] = np.where(table["Wickets"] > 0, table["Runs Conceded"] / table["Wickets"], table["Runs Conceded"])
    return table


def team_summary(data):
    if data.empty:
        return pd.DataFrame(columns=["Team", "Matches", "Wins", "Win %", "Runs Scored", "Wickets"])
    winners = data.groupby("Match_Key")["Wining Team"].first()
    rows = []
    for team in sorted(set(data["Batting_Team"]) | set(data["Bowling_Team"])):
        matches = data[(data["Batting_Team"] == team) | (data["Bowling_Team"] == team)]["Match_Key"].nunique()
        rows.append({"Team": team, "Matches": matches, "Wins": int((winners == team).sum()), "Win %": 100 * (winners == team).sum() / max(matches, 1), "Runs Scored": data.loc[data["Batting_Team"] == team, "Total_Runs"].sum(), "Wickets": data.loc[data["Bowling_Team"] == team, "Bowler_Wickets"].sum()})
    return pd.DataFrame(rows).sort_values("Win %", ascending=False)


def team_matches(data, team):
    relevant = data[(data["Batting_Team"] == team) | (data["Bowling_Team"] == team)]
    history = relevant.groupby("Match_Key", as_index=False).agg(Match=("Match_Name", "first"), Date=("Date", "first"), Venue=("Venue", "first"), **{"Venue Short": ("Venue Short", "first")}, Winner=("Wining Team", "first"))
    scores = data[data["Batting_Team"] == team].groupby("Match_Key")["Total_Runs"].sum()
    history["Runs"] = history["Match_Key"].map(scores).fillna(0).astype(int)
    history["Outcome"] = np.where(history["Winner"] == team, "Win", "Loss")
    return history.sort_values("Date").tail(10)


def show_graph(data, x, y, title, color=None):
    """Render only the graph family selected in the sidebar."""
    if data.empty:
        st.info("No data is available for this graph.")
        return
    graph = st.session_state.graph_type
    chart_data = data.copy()
    display_x = x
    if x == "Venue":
        chart_data["Venue code"] = chart_data["Venue"].map(VENUE_SHORT_FORMS).fillna(chart_data["Venue"])
        display_x = "Venue code"
        venue_pairs = chart_data[["Venue", "Venue code"]].drop_duplicates().sort_values("Venue code")
        st.caption("Venue key: " + "  •  ".join(f"{row['Venue code']} — {row['Venue']}" for _, row in venue_pairs.iterrows()))
    if graph == "Plotly":
        st.plotly_chart(px.line(chart_data, x=display_x, y=y, color=color, markers=True, title=title, template="plotly_dark"), use_container_width=True)
        return
    fig, axis = plt.subplots(figsize=(9, 4))
    if graph == "Line":
        for label, part in chart_data.groupby(color) if color else [(None, chart_data)]:
            axis.plot(part[display_x].astype(str), part[y], marker="o", label=label)
        if color: axis.legend(title=color)
    elif graph == "Bar":
        if color:
            sns.barplot(data=chart_data, x=display_x, y=y, hue=color, ax=axis, palette="viridis")
        else:
            axis.bar(chart_data[display_x].astype(str), chart_data[y], color="#ff0000")
    elif graph == "Histogram":
        axis.hist(chart_data[y].dropna(), bins=min(12, max(3, len(chart_data))), color="#6cff43", edgecolor="white")
        axis.set_xlabel(y)
    elif graph == "Histplot":
        sns.histplot(chart_data[y].dropna(), bins=min(12, max(3, len(chart_data))), kde=True, ax=axis, color="#ff43ba")
        axis.set_xlabel(y)
    elif graph == "Scatterplot":
        sns.scatterplot(data=chart_data, x=display_x, y=y, hue=color, s=100, ax=axis, palette="viridis")
    elif graph == "Pie":
        pie_data = chart_data.groupby(display_x, as_index=False)[y].sum()
        axis.pie(pie_data[y], labels=pie_data[display_x], autopct="%1.1f%%", startangle=90)
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


st.markdown("""<style>
.stApp{background:#10131d;color:#f5f6fb}.main .block-container{max-width:1500px;padding-top:1.4rem}.stApp [data-testid="stSidebar"]{background:#0b0e15;border-right:1px solid #242939}.stApp h1,.stApp h2,.stApp h3{color:#f8f9ff}.topbar{display:flex;align-items:center;justify-content:space-between;background:linear-gradient(90deg,#152d77,#233f9b);padding:1rem 1.45rem;border-radius:16px;margin-bottom:1rem;box-shadow:0 9px 24px #03050e80}.topbar-brand{font-size:1.4rem;font-weight:800;letter-spacing:.3px}.topbar-brand span{color:#ffb31a}.topbar-links{font-weight:600;word-spacing:1.3rem;color:#dce5ff}.panel{background:#181d2a;border:1px solid #2a3041;border-radius:18px;padding:1rem;box-shadow:0 10px 22px #05070e45}.panel-title{font-weight:800;font-size:1.15rem;margin-bottom:.65rem}.fixture{background:#202636;border-left:4px solid #f7941d;border-radius:11px;padding:.8rem;margin:.6rem 0}.fixture-meta{color:#9aa5ba;font-size:.76rem;font-weight:700}.fixture-teams{font-size:1rem;font-weight:800;margin-top:.35rem}.fixture-result{color:#f7ac2c;margin-top:.35rem;font-size:.85rem}.leader-card{min-height:252px;border-radius:18px;padding:1.1rem 1.25rem;background:radial-gradient(circle at 76% 20%,#ffdb73 0,#f7981d 31%,#e84e22 82%);position:relative;overflow:hidden;color:white}.leader-card:before{content:'';position:absolute;width:390px;height:390px;border:48px solid #ffffff20;border-radius:50%;left:-145px;bottom:-250px}.leader-kicker{font-weight:800;letter-spacing:.09em;font-size:.75rem}.leader-name{font-size:1.85rem;font-weight:900;margin-top:1rem}.leader-stat{font-size:3rem;font-weight:900;line-height:1}.leader-photo{position:absolute;right:1.2rem;bottom:-.3rem;width:205px;height:205px;object-fit:cover;border-radius:50%;border:7px solid #ffffff55;animation:rise 3.2s ease-in-out infinite}.leader-team{background:#ffffff2a;display:inline-block;border-radius:20px;padding:.35rem .7rem;margin-top:.7rem;font-weight:700}.mini-logo{width:26px;height:26px;object-fit:contain;vertical-align:middle;margin-right:.4rem}.player-card{background:#171c29;border:1px solid #30384c;border-radius:18px;padding:12px;text-align:center;animation:float 2.8s ease-in-out infinite}.player-card img{width:94px;height:94px;object-fit:cover;border-radius:50%;border:3px solid #ff9c25}@keyframes float{50%{transform:translateY(-9px)}}@keyframes rise{50%{transform:translateY(-10px)}}div[data-testid="stMetric"]{background:#1a2030;border:1px solid #30384c;padding:.6rem;border-radius:12px}.stDataFrame{border:1px solid #30384c;border-radius:12px;overflow:hidden}
</style>""", unsafe_allow_html=True)

st.sidebar.image("ipl-logo-new-old.png", width=115)
st.sidebar.title("IPL Insight Hub")
source = st.sidebar.text_input("Live CSV URL (optional)", value="ipl_cleaned.csv")
try:
    df = load_data(source.strip() or "ipl_cleaned.csv")
except Exception as error:
    st.error(f"Could not load the CSV: {error}")
    st.stop()
venues = sorted(df["Venue"].dropna().unique())
chosen_venues = st.sidebar.multiselect("Venue filter", venues, placeholder="All venues")
if chosen_venues: df = df[df["Venue"].isin(chosen_venues)].copy()
st.sidebar.selectbox("Graph type", GRAPH_TYPES, key="graph_type")
page = st.sidebar.radio("Navigate", ["Home", "Players", "Teams", "Player comparison", "Team comparison", "Chatbot", "About"])
teams = sorted(set(df["Batting_Team"]) | set(df["Bowling_Team"]))

if page == "Home":
    summary = team_summary(df)
    batting = player_batting(df)
    if batting.empty or df.empty:
        st.warning("No data available for the selected filters. Please adjust your selections.")
        st.stop()
    leader = batting.nlargest(1, "Runs").iloc[0]
    latest_df = df.groupby("Match_Key", as_index=False).agg(Match=("Match_Name", "first"), Date=("Date", "first"), Venue=("Venue", "first"), Winner=("Wining Team", "first")).sort_values("Date", ascending=False)
    if latest_df.empty:
        st.warning("No match data available for the selected filters. Please adjust your selections.")
        st.stop()
    latest = latest_df.iloc[0]
    st.markdown("<div class='topbar'><div class='topbar-brand'>🏏 IPL <span>INSIGHT HUB</span></div><div class='topbar-links'>HOME · OVERVIEW · POINTS TABLE · SQUADS</div></div>", unsafe_allow_html=True)
    left, centre, right = st.columns([1.05, 1.55, 1.05], gap="medium")
    with left:
        st.markdown("<div class='panel'><div class='panel-title'>Fixtures & results</div>", unsafe_allow_html=True)
        team = st.selectbox("Team", teams, key="home_team")
        for _, fixture in team_matches(df, team).sort_values("Date", ascending=False).head(4).iterrows():
            opponent = fixture["Match"].replace(team, "").replace(" vs ", "").strip()
            col_img, col_txt = st.columns([1, 1])
            with col_img:
                try:
                    st.image(team_logo(team), width=100)
                except Exception:
                    st.image(fallback_image(team), width=100)
            with col_txt:
                st.markdown(f"<div class='fixture'><div class='fixture-meta'>{fixture['Date']} · {fixture['Venue Short']}</div><div class='fixture-teams'>{team} <span style='color:#8e98ac'>vs</span> {opponent}</div><div class='fixture-result'>{fixture['Outcome']} · {fixture['Runs']} runs</div></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with centre:
        c_left, c_right = st.columns([3,1])
        with c_left:
            st.markdown(f"<div class='leader-card'><div class='leader-kicker'>ORANGE CAP LEADER · {int(df['Season'].iloc[0])}</div><div class='leader-name'>{leader['Batter']}</div><div class='leader-stat'>{int(leader['Runs'])}</div><div>runs · SR {leader['Strike Rate']:.1f}</div><div class='leader-team'>{leader['Team']} · High score {int(leader['High Score'])}</div></div>", unsafe_allow_html=True)
        with c_right:
            try:
                st.image(player_image(leader['Batter']), width=205)
            except Exception:
                st.image(fallback_image(leader['Batter']), width=205)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Matches", df["Match_Key"].nunique()); m2.metric("Teams", len(teams)); m3.metric("Players", df["Batter"].nunique()); m4.metric("Season runs", f"{int(df['Total_Runs'].sum()):,}")
    with right:
        st.markdown("<div class='panel'><div class='panel-title'>Latest result</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='fixture'><div class='fixture-meta'>{latest['Date']} · {latest['Venue']}</div><div class='fixture-teams'>{latest['Match']}</div><div class='fixture-result'>Winner: {latest['Winner']}</div></div>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title' style='margin-top:1rem'>Points table</div>", unsafe_allow_html=True)
        st.dataframe(summary[["Team", "Matches", "Wins", "Win %"]].head(7).round(1), hide_index=True, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    bottom_left, bottom_right = st.columns([1.55, 1], gap="medium")
    with bottom_left:
        st.markdown("<div class='panel-title' style='margin-top:1rem'>Top player records</div>", unsafe_allow_html=True)
        leaders = batting.nlargest(8, "Runs")[["Batter", "Team", "Matches", "Runs", "Strike Rate", "High Score"]].round(1)
        st.dataframe(leaders, hide_index=True, use_container_width=True)
    with bottom_right:
        recent = team_matches(df, team).copy(); recent["Game"] = np.arange(1, len(recent) + 1)
        show_graph(recent, "Game", "Runs", f"{team} form — latest 10", "Outcome")
    st.markdown("<div class='panel-title' style='margin-top:1rem'>IPL 2026 playoff path</div>", unsafe_allow_html=True)
    st.dataframe(PLAYOFFS_2026, hide_index=True, use_container_width=True)

elif page == "Players":
    batting, bowling = player_batting(df), player_bowling(df)
    role = st.radio("Player role", ["Batter", "Bowler"], horizontal=True)
    table, name = (batting, "Batter") if role == "Batter" else (bowling, "Bowler")
    team_filter = st.selectbox("Team", ["All teams"] + teams)
    choices = table if team_filter == "All teams" else table[table["Team"] == team_filter]
    player = st.selectbox("Select player", sorted(choices[name]))
    row = table[table[name] == player].iloc[0]
    st.markdown(f"<div class='hero'><h1>{player}</h1><p>{row['Team']} · {role}</p></div>", unsafe_allow_html=True)
    try:
        st.image(player_image(player), width=200)
    except Exception:
        st.image(fallback_image(player), width=200)
    st.markdown(f"<div class='player-card'><br><b>{player}</b><br><small>Animated player profile</small></div>", unsafe_allow_html=True)
    metrics = st.columns(6)
    if role == "Batter":
        labels = [("Runs", row["Runs"]), ("Balls played", row["Balls"]), ("Strike rate", f"{row['Strike Rate']:.1f}"), ("Average", f"{row['Average']:.1f}"), ("High score", row["High Score"]), ("Fours / sixes", f"{row['Fours']} / {row['Sixes']}")]
        detail = df[df["Batter"] == player].groupby(["Match_Key", "Match_Name", "Date", "Venue", "Venue Short"], as_index=False)["Runs"].sum().rename(columns={"Match_Name":"Match"})
        chart_x, chart_y = "Venue", "Runs"
    else:
        labels = [("Wickets", row["Wickets"]), ("Balls bowled", row["Balls Bowled"]), ("Economy", f"{row['Economy']:.2f}"), ("Average", f"{row['Average']:.1f}"), ("Dot balls", row["Dot Balls"]), ("4s / 6s conceded", f"{row['Fours Conceded']} / {row['Sixes Conceded']}")]
        detail = df[df["Bowler"] == player].groupby(["Match_Key", "Match_Name", "Date", "Venue", "Venue Short"], as_index=False)["Bowler_Runs_Conceded"].sum().rename(columns={"Match_Name":"Match", "Bowler_Runs_Conceded":"Runs Conceded"})
        chart_x, chart_y = "Venue", "Runs Conceded"
    for column, (label, value) in zip(metrics, labels): column.metric(label, value)
    show_graph(detail, chart_x, chart_y, f"{player} performance by venue", "Match")
    st.dataframe(detail.drop(columns=["Match_Key"]), use_container_width=True, hide_index=True)
    with st.expander("Show all player photos"):
        cards = st.columns(6)
        for index, person in enumerate(sorted(batting["Batter"].unique())):
            with cards[index % 6]:
                try:
                    st.image(player_image(person), width=150)
                except Exception:
                    st.image(fallback_image(person), width=150)
                st.caption(person)

elif page == "Teams":
    st.title("Select a team")
    logo_grid = st.columns(5)
    for index, team in enumerate(teams):
        with logo_grid[index % 5]:
            st.image(team_logo(team), width=100)
            if st.button(team, key=f"team_{team}", use_container_width=True): st.session_state.selected_team = team
    team = st.session_state.get("selected_team", teams[0])
    st.header(f"{team} — real match history")
    history = team_matches(df, team)
    st.metric("Win percentage", f"{(history['Outcome'] == 'Win').mean() * 100:.1f}%")
    show_graph(history, "Venue", "Runs", "Latest 10 match scores by venue", "Outcome")
    st.dataframe(history.drop(columns=["Match_Key"]), use_container_width=True, hide_index=True)

elif page == "Player comparison":
    st.title("Player comparison")
    kind = st.radio("Compare", ["Batters", "Bowlers"], horizontal=True)
    table, name = (player_batting(df), "Batter") if kind == "Batters" else (player_bowling(df), "Bowler")
    selected = st.multiselect("Choose 2–4 players", sorted(table[name]), default=sorted(table[name])[:2], max_selections=4)
    compare = table[table[name].isin(selected)]
    if len(compare) >= 2:
        st.dataframe(compare.round(2), use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        with c1: show_graph(compare, name, "Runs" if kind == "Batters" else "Wickets", "Primary comparison", "Team")
        with c2: show_graph(compare, name, "Strike Rate" if kind == "Batters" else "Economy", "Rate comparison", "Team")
    else: st.info("Select at least two players.")

elif page == "Team comparison":
    st.title("Team comparison")
    summary = team_summary(df)
    selected = st.multiselect("Choose 2–4 teams", teams, default=teams[:2], max_selections=4)
    compare = summary[summary["Team"].isin(selected)]
    st.dataframe(compare.round(2), use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    with c1: show_graph(compare, "Team", "Win %", "Win percentage comparison", "Team")
    with c2: show_graph(compare, "Team", "Runs Scored", "Runs scored comparison", "Team")

elif page == "Chatbot":
    st.title("🏏 IPL AI Assistant")
    st.write("Ask me anything about IPL history, player stats, or general cricket knowledge!")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about IPL records, current season analysis, or player stats..."):
        st.chat_message("user").markdown(prompt)
        
        
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            try:
                rapidapi_key = os.getenv("RAPIDAPI_KEY")
                if not rapidapi_key:
                    try:
                        rapidapi_key = st.secrets["RAPIDAPI_KEY"]
                    except (KeyError, FileNotFoundError):
                        raise RuntimeError("Set RAPIDAPI_KEY in Streamlit secrets.")

                url = "https://chatgpt-42.p.rapidapi.com/conversationgpt4-2"
                
                system_context = f"You are a helpful IPL AI Assistant. The user is currently looking at an IPL dashboard. The active teams in the dataset are: {', '.join(teams)}."

                payload = {
                    "messages": st.session_state.messages,  
                    "system_prompt": system_context,
                    "temperature": 0.9,
                    "top_k": 5,
                    "top_p": 0.9,
                    "max_tokens": 512, 
                    "web_access": False
                }
                
                headers = {
                    "x-rapidapi-key": rapidapi_key,
                    "x-rapidapi-host": "chatgpt-42.p.rapidapi.com",
                    "Content-Type": "application/json"
                }

                response = requests.post(url, json=payload, headers=headers)
                response.raise_for_status() 
                
                data = response.json()
                
                if "result" in data:
                    bot_reply = data["result"]
                elif "choices" in data:
                    bot_reply = data["choices"][0]["message"]["content"]
                elif "response" in data:
                    bot_reply = data["response"]
                else:
                    bot_reply = str(data) 

                st.markdown(bot_reply)
                st.session_state.messages.append({"role": "assistant", "content": bot_reply})
                
            except Exception as e:
                st.error(f"Could not reach the RapidAPI Assistant: {e}")


else:
    st.title("About this project")
    st.write("This dashboard analyses official 2026 IPL ball-by-ball data. It is built with Python, Streamlit, and Pandas. The source code is available on [GitHub](https://github.com/lakshay2182/ipl-analysis-2026).")
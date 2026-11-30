# Data maninpulation and visualization libraries
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import folium 
import scipy.stats as stats
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go 
from plotly.subplots import make_subplots

# For Folium
from streamlit_folium import st_folium
from streamlit_option_menu import option_menu
from folium.plugins import MousePosition

# Statistics and forecasting models 
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from prophet import Prophet

# Model Metrics
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error, mean_squared_error

import warnings
warnings.filterwarnings("ignore")

###########################################################################################################################

st.set_page_config(page_title = "Haiti Food Economy", layout = "wide")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_food_prices.csv")
    return df

df = load_data()

# Rename columns
df = df.rename(columns = {"Department": "region", "City": "city", "usdprice": "us_price"})

# Drop 'Market' column (a duplicated column)
df = df.drop("market", axis = 1)

# Convert date column to datetime
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year

##############################################################################################################################

# Create menu options with tabs and icons
selected = option_menu(menu_title = None, 
                       options = [
                           "Overview",
                           "Market",
                           "Geographic",
                           "Time Series",
                           "Key Findings"
                       ],
                       icons = [
                           "house",
                           "bar-chart",
                           "globe",
                           "graph-up",
                           "lightbulb"
                       ],
                       orientation = "horizontal",
                       styles = {
                           "container": {
                               "padding": "0!important",
                           },
                            "icon": {
                                "font-size": "18px",
                                "color":"gold"
                        },
                            "nav-link": {
                                "font-size": "16px",
                                "text-align": "center",
                            },
                            "nav-link-selected": {
                                "background-color": "#0E73B8",
                                "color": "white"
                            }
                       })

# Display filters sidebar when selecting Market and Geographic tabs
if selected in ["Market"]:
    st.sidebar.title("Haiti Market Intelligence")
    st.sidebar.caption("""Data Source: World Food Programme (WFP)""")
    st.sidebar.markdown("---")
    
    st.sidebar.subheader("Filter Analysis:")
    st.sidebar.write("")

    # create filter with "All" option
    regions = ["All"] + sorted(df['region'].unique().tolist())
    commodities = ["All"] + sorted(df["commodity"].unique().tolist())
    years = ["All"] + sorted(df["year"].unique().tolist())

    selected_region = st.sidebar.selectbox("Region", regions)
    selected_food = st.sidebar.selectbox("Commodity", commodities)
    selected_year = st.sidebar.selectbox("Year", years)

    # Aplly filters to web app
    filtered_df = df.copy()
    if selected_region != "All":
        filtered_df = filtered_df[filtered_df['region'] == selected_region]
    if selected_food != "All":
        filtered_df = filtered_df[filtered_df['commodity'] == selected_food]
    if selected_year != "All":
        filtered_df = filtered_df[filtered_df['year'] == selected_year]
#####################################################################################################################################

#===============================================================================================================
#====================================== Overview Tab =======================================================
#===============================================================================================================

if selected == "Overview":
    st.subheader("Welcome!")
    st.image("haiti_data.png", width = 1000)
    st.write("")
    st.write("")


    st.markdown("""Haiti's food markets have experienced rising prices and growing regional inequality over the past two decades.
    Using food price data collected across all ten departments, this project explores market dynamics through exploratory data analysis, time series forecasting, and geospatial mapping. 
    The goal is to understand how inflation, economic shocks, and geographic factors influence food affordability and access throughout Haiti.
   
   
   #### Data Source
The project uses historical food price data collected across Haiti's ten departments from 2005 to 2023.
The dataset was obtained from Kaggle, but the original source is the World Food Programme (WFP), which conducts regular market monitoring across the country.
The dataset includes: geographic locations, market level observations, food category, unit measurements, commodity types, and prices ($) for staples such as rice, beans, maize, and cooking oil.

 #### Methodology 
- Cleaning the date column and extracting year and month for improved temporal analysis
- Exploratory Data Analysis (EDA) to identify trends, anomalies, and market patterns
- Assessed outliers and regional price disparities across departments and markets

#### Time Series Analysis
- Performed trend, seasonality, and residual decomposition
- Evaluated stationarity using Augmented Dickey-Fuller (ADF) test
- Utilized ACF and PACF diagnostics to support forecasting selection


#### Geospatial Analysis (Folium)
- Developed interactive department-level maps
- Mapped commodity cost concentrations to identify high-price regions
- Visualized market-level locations using marker clustering
    """)

    st.write("")

        # create expander to show/hide dataset preview
    with st.expander("Click for Dataset Preview"):
        preview_df = df.drop(columns=["date"])
        st.dataframe(preview_df.head(9))
        st.write("")
        st.write("")
        st.write("Number of Rows:", df.shape[0])
        st.write("Number of Columns:", df.shape[1])

    st.write("")
    st.write("")
    # About me
    st.subheader("About Me")
    st.markdown("""
            My name is Carl Christian Legros, and I am passionate about using data to tell stories that matter.
            I believe that behind every dataset are real people, communities, and decisions. My work focuses on turning information into insights that help uncover challenges, reveal opportunities, and support better outcomes. 
            Through projects like this one, I aim to combine curiosity, analytical thinking, and a commitment to meaningful impact to better understand the world around us.
            """)    
    
    st.write("")
    st.write("")

    # About me    
    st.subheader("Let's Connect")
    st.info("""
                    [**LinkedIn**](https://www.linkedin.com/in/carllegros/)    
                    [**GitHub**](https://github.com/carl3991)
                    """
                )
#################################################################################################################

     #=============================================================
     #================== Market Overview Tab ========================
     #============================================================
elif selected == "Market":
        tab1, tab2 = st.tabs(["Key Performance Indicators", "Inside Haiti's Food Market"])

        with tab1:
         
            # Median, min, and max calculation
            kpi1 = filtered_df['us_price'].median()
            kpi2 = filtered_df['us_price'].min()
            kpi3 = filtered_df['us_price'].max()

            # Year to year growth
            curr_year = filtered_df[ filtered_df["year"] == filtered_df["year"].max()]["us_price"].median() # current year in dataset
            previous_year = filtered_df[ filtered_df["year"] == filtered_df["year"].max()-1]["us_price"].median() # previous year in dataset
            growth_pct = ((curr_year - previous_year) / previous_year) * 100 # growth percentage formula

            # Display metrics
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Median Food Price", f"${kpi1:,.2f}")
            with col2:
                st. metric("Year to Year Price Growth", f"{growth_pct:,.2f}%")


            col3, col4  = st.columns(2)
            with col3:
                st.metric("Highest Food Price", f"${kpi3:,.2f}")
            with col4:
                st.metric("Lowest Food Price", f"${kpi2:,.2f}")

            st.write("")

            st.info(
            "A food item costing $0.06 may seem almost free from a U.S. perspective. However, when viewed against local wages and living conditions in Haiti, that same purchase can represent a much larger share of a family's daily budget. Food affordability depends not only on price, but also on purchasing power."
        )

        with tab2:
         
         st.subheader("Median Prices by Food Category and Region")
             
             # create color palette
         group_bar_palette = [ "#E64A19", "#F9A825", "#81C784",  "#189F1F", 
                 "#1565C0"]

         
         group = filtered_df.groupby(["region", "food_type"])["us_price"].median().reset_index().sort_values(by="us_price", ascending = False)
             
         fig4 = px.bar(group, x = "region", y = "us_price", barmode= "group", text_auto = True, custom_data=["food_type"],
                               color = "food_type", color_discrete_sequence= group_bar_palette)
         fig4.update_layout(xaxis_title = "Region", yaxis_title = "Median Price", legend = dict(
                     title = "Food Category")
                          )
         fig4.update_yaxes(tickprefix= "$")
         fig4.update_traces( textfont_color = "black",
                            texttemplate = "%{y:,.2f}",
                             hovertemplate = "<b>%{x}</b> <br>" +
                                    "%{customdata[0]}<br>"+
                                    "Median Price: <b>$%{y:,.2f}</b>" +
                                    "<extra> Haiti Food Market</extra>")
             
         st.plotly_chart(fig4, use_container_width=True)
         st.divider()
         
         st.subheader("Most Expensive Food Category")

             # Create median food price by food type for barplot
         foodtype_price = filtered_df.groupby("food_type", as_index= False)["us_price"].median().sort_values(by="us_price",ascending = False)

         fig1 = px.bar(foodtype_price, x = "food_type", y = "us_price", color= 'us_price', color_continuous_scale= px.colors.sequential.RdBu_r)
         fig1.update_traces(marker_line_color = "black", marker_line_width = 0.4,
                                hovertemplate = "<b> %{x}</b> <br>" + 
                                "$%{y:,.2f}" +
                                "<extra> Food Category </extra>")
         fig1.update_layout(xaxis_title = "Food Type", yaxis_title = "Median Price", coloraxis_colorbar = dict(
                 title = "Median Price ($)"
             ) )
         fig1.update_yaxes(tickprefix="$")
         
         st.plotly_chart(fig1, use_container_width= True)
         st.divider()
         
         st.subheader("Most Expensive Commodities")
         
             # Create median price by commodity for barplot
         commodity_price  = filtered_df.groupby("commodity", as_index = False)['us_price'].median()
         commodity_price = commodity_price.sort_values(by = "us_price",ascending = False)

         # create custom palette
         my_colors = ["red" if com == "Oil (vegetable, imported)" else "blue"
                      for com in commodity_price["commodity"]]

         fig2 = px.bar(commodity_price, x = "us_price", y = "commodity", orientation = "h")#, color_continuous_scale= px.colors.sequential.RdBu_r)
         fig2.update_traces(marker_color = my_colors, marker_line_color = "white", marker_line_width = 0.3,
                                    hovertemplate = "<b> %{y}</b> <br>" + 
                                    "$%{x:,.2f}" +
                                    "<extra> Commodity </extra>")
         fig2.update_layout(xaxis_title = "Median Price", yaxis_title = "Commodity", coloraxis_colorbar = dict(
                     title = "Median Price ($)"
                 ) )
         fig2.update_xaxes(tickprefix="$")
         fig2.update_yaxes(categoryorder = "total ascending")
             
         st.plotly_chart(fig2, use_container_width= True)    
         
         
         st.divider()
         st.subheader("Measurement Frequency Across Commodities")

         # Create donut chart
         unit_frequency = filtered_df['unit'].value_counts().reset_index()
         unit_frequency.columns = ['unit','frequency']
         
         fig3 = px.pie(unit_frequency, names = "unit", values = "frequency", hole=0.7,
                        color_discrete_sequence= px.colors.sequential.YlGnBu_r)
         fig3.update_traces(hovertemplate = "<b>%{label}</b> <br>" +
                                "Total Record: %{value} <br>" +
                                "Share: %{percent}"
                                "<extra>Unit Proportion</extra>")
         
         st.plotly_chart(fig3, use_container_width= True)
         
         st.divider()
                     # violin plot
         st.subheader("Price Distribution by Food Type")
         fig_violin = px.violin(filtered_df, x = "food_type", y ="us_price")
         fig_violin.update_layout(xaxis_title = "Food Type" , yaxis_title = "Price") 
         fig_violin.update_yaxes(tickprefix ="$")
         fig_violin.update_traces(fillcolor = "darkblue", line_color = "gold")
             
         st.plotly_chart(fig_violin, use_container_width=True)

         st.subheader("Staple Cost Evolution")

        
        # create the trend object and plot it
         year_price = filtered_df.groupby("year", as_index=False)['us_price'].median()

         trend1 = px.line(year_price, x = 'year', y = 'us_price', markers = True)


         trend1.update_traces( line = dict(color="blue", width=9), marker = dict(size = 7, color = "white"),
                            hovertemplate = "Median Price: <b>$%{y:,.2f}</b>" +
                            "<extra></extra>")
         trend1.add_scatter(x=year_price['year'],y=year_price['us_price'],mode='lines',line=dict(color='red', width=4),showlegend=False,
                             hoverinfo='skip')
         trend1.update_layout(xaxis_title = "Year", yaxis_title = "Median Price", hovermode = "x unified")
         trend1.update_yaxes(tickprefix = "$")

        # Display trend
         st.plotly_chart(trend1, use_container_width=True)

         st.divider()
         st.subheader("Price Trend by Region")

         dept_price = filtered_df.groupby(["year", "region"], as_index=False)['us_price'].median()
        
         trend2 = px.line(dept_price, x = 'year', y = 'us_price', color = "region", custom_data="region")
         trend2.update_traces( line = dict(width=3), 
                                hovertemplate = "<b> %{x}</b> <br>" +
                                "Region: %{customdata[0]} <br>"
                                "Median Price: <b>$%{y:,.2f}</b>" +
                                "<extra></extra>")
         trend2.update_layout(xaxis_title = "Year", yaxis_title = "Median Price", legend = dict(title = "Region"))
         trend2.update_yaxes(tickprefix = "$")
        
            # Display trend2
         st.plotly_chart(trend2, use_container_width=True)

######################################################################################################################

     #=============================================================
     #==================Geographic Analysis Tab================
     #============================================================
elif selected == "Geographic":
     st.subheader("Regional Distribution of Median Prices")
     st.divider()
     st.markdown(""" This map displays the median rice price (USD) for each Haitian department.
                    Larger circles indicate higher median prices.""")
     st.markdown("""""")
     st.info("""Red circles represent the percentage of total spending allocated to the two most important commodities in each region. """)
     st.write("")
     st.write("")

     ########## Data Preparation
     median_prices = df.groupby("region")['us_price'].median().reset_index()
     median_prices = median_prices.sort_values(by='us_price', ascending=False)

     # Manually typing Haiti's each department coordinate
     dept_coords = {
    'Artibonite': [19.45, -72.683333],
	'Centre':[19.15, -72.016667],
	"Grande'Anse":[18.616667, -74.083333],
	'North':[19.757778, -72.204167],
	'North-East':[19.55, -71.733333],
	'North-West':[19.939051, -72.8319],
	'South':[18.2, -73.75],
	'South-East':[18.234167, -72.534722],
	'West':[18.539167, -72.335]
     }

     # Create a table for the coordinates with their respective region
     coord_df = pd.DataFrame([
         {
         "region": dept,
         "longitude": co[0] ,
         "latitude": co[1]}
    for dept, co in dept_coords.items()
])

     # Merge median_prices and coord_df tables together
     map_df = median_prices.merge(coord_df, on = "region", how = "left")

     # Show highest and lowest median prices
     highest_price = map_df.loc[map_df["us_price"].idxmax()]
     lowest_price = map_df.loc[map_df["us_price"].idxmin()]
     
     #  display metrics
     col1, col2 = st.columns(2)
     with col1:
             st.metric("Highest Median Price", highest_price["region"], f"${highest_price['us_price']:.2f}")
     with col2:
             st.metric("Lowest Median Price",lowest_price["region"],f"${lowest_price['us_price']:.2f}")


    # create original map with Haiti's coordinates
     m = folium.Map(location = [18.971187, -72.285215], zoom_start = 8)

     ######## Calculate top 2 commodity share spending for all region ########

        # Artibonite
     artibonite_df = df[df['region'] == 'Artibonite']
        # Total number of rows for Artibonite
     total_count = len(artibonite_df)
        # Number of rows for the top 2 commodities
     top_2_commodities = artibonite_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = artibonite_df[artibonite_df['commodity'].isin(top_2_commodities)].shape[0]
        # Calculate proportion
     prop1= top_2_count / total_count



        # Nort-West
     nw_df = df[df['region'] == 'North-West']
             # Total number of rows for North-West
     total_count = len(nw_df)
             # Number of rows for the top 2 commodities
     top_2_commodities = nw_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = nw_df[nw_df['commodity'].isin(top_2_commodities)].shape[0]
             # Calculate proportion
     prop2= top_2_count / total_count



        # West
     west_df = df[df['region'] == 'West']
             # Total number of rows for West
     total_count = len(west_df)
     top_2_commodities = west_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = west_df[west_df['commodity'].isin(top_2_commodities)].shape[0]
             # Calculate proportion
     prop3 = top_2_count / total_count


        # Centre 
     centre_df = df[df['region'] == 'Centre']
             # Total number of rows for Centre
     total_count = len(centre_df)
     top_2_commodities = centre_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = centre_df[centre_df['commodity'].isin(top_2_commodities)].shape[0]
             # Calculate proportion
     prop4 = top_2_count / total_count


        # South
     south_df = df[df['region'] == 'South']
     total_count = len(south_df)
             # Number of rows for the top 2 commodities
     top_2_commodities = south_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = south_df[south_df['commodity'].isin(top_2_commodities)].shape[0]
             # Calculate proportion
     prop5 = top_2_count / total_count


        # South East
     se_df = df[df['region'] == 'South-East']
             # Total number of rows for SE
     total_count = len(se_df)
             # Number of rows for the top 2 commodities
     top_2_commodities = se_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = se_df[se_df['commodity'].isin(top_2_commodities)].shape[0]
             # Calculate proportion
     prop6= top_2_count / total_count


        # North
     north_df = df[df['region'] == 'North']
             # Total number of rows for North
     total_count = len(north_df)
             # Number of rows for the top 2 commodities
     top_2_commodities = north_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = north_df[north_df['commodity'].isin(top_2_commodities)].shape[0]
             # Calculate proportion
     prop7= top_2_count / total_count


        # North-East
     ne_df = df[df['region'] == 'North-East']
             # Total number of rows for NE
     total_count = len(ne_df)
             # Number of rows for the top 2 commodities
     top_2_commodities = ne_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = ne_df[ne_df['commodity'].isin(top_2_commodities)].shape[0]
             # Calculate proportion
     prop8= top_2_count / total_count


        # Grande Anse
     gd_df = df[df['region'] == "Grande'Anse"]
                  # Total number of rows for Grande'Anse
     total_count = len(gd_df)
                  # Number of rows for the top 2 commodities
     top_2_commodities = gd_df['commodity'].value_counts().head(2).index.tolist()
     top_2_count = gd_df[gd_df['commodity'].isin(top_2_commodities)].shape[0]
                  # Calculate proportion
     prop9= top_2_count / total_count

    ###############3 To display each commodity weight====================
     #st.metric("Artibonit", f"{prop1:,.4f}")
     #st.metric("Nort-West", f"{prop2:,.4f}")
     #st.metric("West", f"{prop3:,.4f}")
     #st.metric("Centre", f"{prop4:,.4f}")
     #st.metric("South", f"{prop5:,.4f}")
     #st.metric("South-East", f"{prop6:,.4f}")
     #st.metric("North", f"{prop7:,.4f}")
     #st.metric("North-East", f"{prop8:,.4f}")
     #st.metric("Grande'Anse", f"{prop9:,.4f}")

        # Weight dictionary (from calculated weights above)
     weights = {'Artibonite': 0.3223, 
                'North-West': 0.3636,
                "North-East": 0.3257,
                "Centre": 0.2220,
                "South": 0.2541,
                "South-East": 0.2182,
                "North": 0.2531,
                "West": 0.2292 , 
                "Grande'Anse": 0.2540
                }

     # Add markers to original map
     for _, row in median_prices.iterrows():
        all_coord = dept_coords.get(row['region'])
        if all_coord:
            folium.CircleMarker(
            location=all_coord,
            radius=row['us_price'] * 10,
            fill= True,
            color= 'blue',
            fill_color='blue',
            fill_opacity=0.8,
            tooltip = f"""<b>{row['region']} </b> <br>
                                 Median Price: <b> ${row['us_price']:.2f}</b> <br>
                                 Top 2 Commodity Share: <b>{weights.get(row['region'], 0):.2%}</b>"""
            
         ).add_to(m)

# Loop through weights to create CircleMarkers
     for dept, w in weights.items():
        coords = dept_coords[dept]
        folium.CircleMarker(
            location=coords,
            radius=w * 50,
            color='red',
            fill=True,
            fill_color='red',
            fill_opacity=0.9
        ).add_to(m)


     st_folium(m, height = 800, width = 1200)

############################################################################################################################

     #=============================================================
     #==================Time Series Analysis Tab ===============
     #============================================================
elif selected == "Time Series":
    tab1, tab2, tab3, tab4 = st.tabs(["Decomposition", "Stationarity (ADF)", "Prophet Forecast", "Diagnostic"])

    with tab1:
    
         # Decomposition Analysis
        st.subheader("Monthly Food Price Decomposition")
        st.write("")
        st.markdown("""
         **Interpretation**
         
         - Trend shows the long-term trajectory of food prices.
         - Seasonal component highlights recurring monthly patterns.
         - Residuals represent unexplained fluctuations due to shocks or irregular events.
         """)
         
             # Convert date to datetime
        df["date"] = pd.to_datetime(df["date"])
         
             # create month index
        df["year_month"] = df["date"].dt.to_period("M")
         
             # group prices by month 
        month_price = df.groupby("year_month")['us_price'].median()
         
             # Convert monthly price to a timestamp
        month_price.index = month_price.index.to_timestamp()
         
             # Decompose with monthly seasonality
        decomp_monthly = seasonal_decompose(month_price, model = 'additive', period = 12)
         
             # Extract each decomposition components
        observed = decomp_monthly.observed
        trend = decomp_monthly.trend
        seasonal = decomp_monthly.seasonal
        resid = decomp_monthly.resid
         
             # create plot object
        deco_fig = make_subplots(rows = 4, cols = 1, shared_xaxes= True, subplot_titles= ["Observed Prices", "Trend", "Seasonality", "Residuals"])
         
             # Plot each component with the plot object
        deco_fig.add_trace(go.Scatter(x = observed.index, y = observed.values, mode="lines", name= "Observed", line = dict(color="blue")), 
                                           row=1, col =1)
        deco_fig.add_trace(go.Scatter(x = trend.index, y = trend.values, mode="lines", name= "Trend", line = dict(color="red")), 
                                               row=2, col =1)
        deco_fig.add_trace(go.Scatter(x = seasonal.index, y = seasonal.values, mode="lines", name= "Seasonal", line = dict(color="green")), 
                                               row=3, col =1)
        deco_fig.add_trace(go.Scatter(x = resid.index, y = resid.values, mode="lines", name= "Residuals", line = dict(color="purple")), 
                                               row=4, col =1)
         
        deco_fig.update_layout(title = "", title_x = 0.4, height = 1000)
         
        st.plotly_chart(deco_fig, use_container_width=True)

        
    with tab2:        
        st.markdown("""An Augmented Dickey-Fuller (ADF) test was conducted to evaluate stationarity. 
                        The original monthly median food price series was found to be non-stationary (p = 0.999), indicating the presence of long-term trends. 
                        After first differencing and log-differencing, the transformed series became stationary (p < 0.001), 
                        suggesting that the underlying non-stationarity is primarily trend-driven.""")
            
        df["date"] = pd.to_datetime(df["date"])
        series = (df.groupby(df["date"].dt.to_period("M"))["us_price"].median())
        series.index = series.index.to_timestamp()
                
                        # ADF original result
        adf_result = adfuller(series.dropna())
                
                        # ADF with differencing
        diff_series = series.diff().dropna()
        adf_diff = adfuller(diff_series)
                
                        # ADF with Log transformation and differencing
        log_diff_series = np.log(series).diff().dropna()
        adf_log_diff = adfuller(log_diff_series)
                
            # Comparison ADF table    
        adf_table = pd.DataFrame({
                        "Series": ["Original", "Differenced", "Log-Differenced"],
                        "ADF Statistic": [adf_result[0], adf_diff[0], adf_log_diff[0]],
                        "ADF P-value": [adf_result[1], adf_diff[1], adf_log_diff[1]],
                        "Stationarity": ["NO", "YES", "YES"]
                    })
                
        st.dataframe(adf_table)


    with tab3:
        st.write("")
        st.write("")

        # PREPARE DATA FOR PROPHET MODEL
        df["date"] = pd.to_datetime(df["date"])
        series = (df.groupby(df["date"].dt.to_period("M"))["us_price"].median())
        series.index = series.index.to_timestamp()
        
        prophet_df = series.reset_index() 

        prophet_df.columns = ["ds", "y"]

        # PROPHET MODEL
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            interval_width=0.80
        )

        model.fit(prophet_df) # model fit

        # FORECAST
        future = model.make_future_dataframe( periods=24,freq="MS")

        forecast = model.predict(future)

        # Historical portion
        historical = forecast.iloc[:len(prophet_df)]

        st.session_state["historical"] = historical

        # Forecast portion only
        future_forecast = forecast.iloc[len(prophet_df):]

        # Actual vs fitted
        residuals = prophet_df["y"].values - historical['yhat'].values

        # Store results together for future use
        st.session_state["prophet_results"] = {
            "model": model,
            "forecast": forecast,
            "historical": historical,
            "residuals": residuals
        }

        # PLOT
        forecast_fig = go.Figure()

        # Historical trend
        forecast_fig.add_trace(
            go.Scatter(
                x=prophet_df["ds"],
                y=prophet_df["y"],
                mode="lines",
                name="Observed",
                line=dict(
                    color="#0038A8",
                    width=3
                ),
                hovertemplate=
                "Date: %{x|%b %Y}<br>" +
                "Median Price: $%{y:,.2f}" +
                "<extra>🇭🇹 Historical</extra>"
            )
        )

        # Upper CI
        forecast_fig.add_trace(
            go.Scatter(
                x=future_forecast["ds"],
                y=future_forecast["yhat_upper"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip"
            )
        )

        # Lower CI
        forecast_fig.add_trace(
            go.Scatter(
                x=future_forecast["ds"],
                y=future_forecast["yhat_lower"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(206,17,38,0.15)",
                name="80% Confidence Interval",
                hoverinfo="skip"
            )
        )

        # Forecast
        forecast_fig.add_trace(
            go.Scatter(
                x=future_forecast["ds"],
                y=future_forecast["yhat"],
                mode="lines",
                name="Forecast",
                line=dict(
                    color="#CE1126",
                    width=3,
                    dash="dash"
                ),
                hovertemplate=
                "Date: %{x|%b %Y}<br>" +
                "Forecast Price: $%{y:,.2f}" +
                "<extra>📈 Prophet Forecast</extra>"
            )
        )

        forecast_fig.update_layout(
            title="Prophet Forecast of Monthly Median Food Prices",
            title_x = 0.4,
            xaxis_title="Year",
            yaxis_title="Median Price (USD)",
            hovermode="x unified",
            height=600
        )

        forecast_fig.update_yaxes(tickprefix="$")

        st.plotly_chart(forecast_fig,use_container_width=True)

        # Model metrics: rmse and mae
        mae = mean_absolute_error(prophet_df["y"], historical["yhat"])
        rmse = np.sqrt(mean_squared_error(prophet_df["y"], historical["yhat"]))
        r2 =  r2_score(prophet_df["y"], historical["yhat"])


        m1,m2, m3 = st.columns(3)
        m1 = f"{r2:,.2f}"
        m2 = f"${mae:,.3f}"
        m3 = f"${rmse:,.3f}"


        # Display metrics
        st.metric("R-squared", m1)
        st.metric("Mean Absolute Error", m2)
        st.metric("Root Mean Squared Error", m3)



    with tab4:
        st.write("")
        st.write("")

        st.info("""Residual diagnostics show that the Prophet model captures the primary trend and seasonal patterns in food prices.
                  Mild residual autocorrelation (Durbin-Watson = 1.652) and significant short-lag correlations suggest that some short-term market dynamics remain unexplained.
                  A small number of extreme price movements also contribute to non-normal residual behavior, indicating the influence of external factors such as economic shocks (mainly unstable exchange rates and inflation), gang violence, and supply disruptions.""")

        # Call back the prohet model residuals
        results = st.session_state["prophet_results"]
        residuals = results["residuals"]

        # Plot residuals
        resid_fig = px.histogram(residuals, nbins=30, title = "Residuals Histogram (Prophet Model)")
        resid_fig.update_layout(xaxis_title = "Residuals", title_x = 0.5)
        resid_fig.update_traces(marker_line_color = "black", marker_line_width = 2, hovertemplate = "")
        st.plotly_chart(resid_fig, use_container_width=True)

        st.divider()
        import scipy.stats as stats
        import plotly.graph_objects as go

        # calculate QQ data
        (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")

        # Plot QQ
        qq = go.Figure()
        qq.add_trace(go.Scatter(x = osm, y = osr, mode = "markers", name = "Residuals"))
        qq.add_trace(go.Scatter(x = osm, y = intercept + slope * osm, mode = "lines", name = "Reference Line", line = dict(color="red")))
        qq.update_layout(title = "Q-Q Plot of Residuals", xaxis_title = "Theoretical Quantiles", yaxis_title = "Sample Qunatiles", title_x = 0.5)
        st.plotly_chart(qq, use_container_width=True)
        
        

        st.divider()

        # ACF and PACF
        st.subheader("Residual Auto Correlation")
        st.write("")
        st.write("")

        # Plot ACF and PACF side by side
        fig, axes = plt.subplots(1, 2, figsize=(7,5))

        # ACF
        plot_acf(residuals, lags=20, alpha=0.05, zero = False , ax=axes[0])
        axes[0].set_title("ACF of Residuals")

        # PACF
        plot_pacf(residuals, lags=20, alpha=0.05, ax = axes[1], method = "ywm", zero = False)
        axes[1].set_title("PACF of Residuals")

        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        for a in axes:
            a.set_ylim(-0.3, 0.5)
        plt.tight_layout()
        st.pyplot(fig)


        st.write("")
        st.write("")
        st.subheader("Ljung-Box, Shapiro, and Durbin-Watson Test")
        st.write("")
        st.write("")
        with st.expander(" A Quick Underdanding of these tests"):
            st.markdown("""
        **Ljung-Box Test**
    
    Checks whether residuals are independent over multiple time lags.
    
    - **p > 0.05:** Residuals appear independent (good).
    - **p <= 0.05:** Residual autocorrelation may still remain (model may have missed some patterns).

    **Shapiro-Wilk Test**
    
    Checks whether residuals follow a normal distribution.
    
    - **p > 0.05:** Residuals are approximately normal.
    - **p <= 0.05:** Residuals deviate from normality.

    **Durbin-Watson Test**
    
    Measures first-order autocorrelation in residuals.
    
    - **~ 2:** Little to no autocorrelation.
    - **< 2:** Positive autocorrelation.
    - **> 2:** Negative autocorrelation.

    Usually, a good forecasting model produces residuals that behave like *random noise*, ie they should be independent, approximately normal, and free from significant autocorrelation.
                    """)


        st.write("")
        st.write("")

        ########################## Display statistical tests

        st.markdown("**Ljung-Box Test**")

        # Ljung-Box 
        lb_results = acorr_ljungbox(residuals, lags = [12], return_df= True )
        st.dataframe(lb_results)
        
        pvalue = lb_results["lb_pvalue"].iloc[0]
        
        if pvalue > 0.05:
            st.success("Residuals appear independent.")
        else:
            st.warning("Residual autocorrelation detected.")

        # Shapiro test
        st.markdown("**Shapiro Test**")
        from scipy.stats import shapiro
        
        shapiro_stat, shapiro_pval = shapiro(residuals)
        shapiro_results = pd.DataFrame({
            "Statistic": [shapiro_stat],
            "P-value": [shapiro_pval]
        })
        st.dataframe(shapiro_results)

        if shapiro_pval > 0.05:
            st.success("Residuals appear to be distributed normally")
        else:
            st.warning("Residuals deviviate from normality")

        # Durbin-Watson test
        st.markdown("**Durbin-Watson**")
        from statsmodels.stats.stattools import durbin_watson
                
        dw_stat = durbin_watson(residuals)
                
        if 1.5 <= dw_stat <= 2.5:
            st.success(f" Durbin-Watson Statistic is {dw_stat:,.3f}. Residuals appear independent.")
        elif dw_stat < 1.5:
            st.warning(f"Durbin-Watson Statistic is {dw_stat:,.3f}. Positive autocorrelation may be present")
        else:
            st.warning(f"Durbin-Watson Statistic is {dw_stat:,.3f}. Negative autocorrelation may be present")
#####################################################################################################################################################
     #=============================================================
     #================== Recommendations Tab ======================
     #=============================================================

elif selected =="Key Findings":

    st.markdown("""
### Conclusion

- Median prices increased by 21.89% between 2005 and 2023.
- Vegetable Oils (imported) were the most expensive commodity category.
- Artibonite and North West consistently recorded with highest median prices.
- National disruptions after 2019 contributed to a noticeable acceleration in food prices.
- Prophet forecast demonstrated continued pressure and shocks in Haiti's staple prices.
""")


    

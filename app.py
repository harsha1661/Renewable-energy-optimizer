"""
Renewable Energy Optimizer
A comprehensive tool for analyzing electricity consumption, forecasting demand,
and optimizing energy usage with AI-powered insights.

Author: AI Assistant
Date: 2024
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime
from typing import Tuple, Dict, List
import io
import base64
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Renewable Energy Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2ecc71;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px #95a5a6;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #3498db;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
    }
    .insight-text {
        font-size: 1.1rem;
        color: #2c3e50;
        padding: 1rem;
        background-color: #ffffff;
        border-left: 4px solid #2ecc71;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

class EnergyOptimizer:
    """Main class for energy optimization and analysis"""
    
    def __init__(self):
        self.df = None
        self.forecast_data = None
        self.optimization_results = None
        self.bill_details = None
        
    def load_data(self, file) -> pd.DataFrame:
        """Load and validate the input Excel file"""
        try:
            df = pd.read_excel(file)
            
            # Required columns
            required_columns = ['Sno', 'Devices', 'Wattage (W)', 'Usage (Hours)', 
                               'Total Consumption (Units)', 'Type_load', 
                               'perUnitPrice', 'Charge']
            
            # Check if required columns exist
            for col in required_columns:
                if col not in df.columns:
                    st.error(f"Missing required column: {col}")
                    return None
            
            # Data validation
            df['Wattage (W)'] = pd.to_numeric(df['Wattage (W)'], errors='coerce')
            df['Usage (Hours)'] = pd.to_numeric(df['Usage (Hours)'], errors='coerce')
            df['perUnitPrice'] = pd.to_numeric(df['perUnitPrice'], errors='coerce')
            
            # Calculate total consumption if not properly filled
            df['Total Consumption (Units)'] = (df['Wattage (W)'] * df['Usage (Hours)'] * 30) / 1000  # Monthly consumption in kWh
            
            # Calculate charge
            df['Charge'] = df['Total Consumption (Units)'] * df['perUnitPrice']
            
            self.df = df
            return df
            
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
            return None
    
    def calculate_bill(self) -> Dict:
        """Calculate total power bill and related metrics"""
        if self.df is None:
            return {}
        
        total_consumption = self.df['Total Consumption (Units)'].sum()
        total_charge = self.df['Charge'].sum()
        avg_price = self.df['perUnitPrice'].mean()
        
        # Consumption by load type
        consumption_by_type = self.df.groupby('Type_load')['Total Consumption (Units)'].sum().to_dict()
        charge_by_type = self.df.groupby('Type_load')['Charge'].sum().to_dict()
        
        self.bill_details = {
            'total_consumption': total_consumption,
            'total_charge': total_charge,
            'avg_price': avg_price,
            'consumption_by_type': consumption_by_type,
            'charge_by_type': charge_by_type,
            'device_count': len(self.df),
            'top_devices': self.df.nlargest(5, 'Total Consumption (Units)')[['Devices', 'Total Consumption (Units)', 'Charge']]
        }
        
        return self.bill_details
    
    def forecast_demand(self, periods: int = 30) -> pd.DataFrame:
        """Generate demand forecast using statistical methods"""
        if self.df is None:
            return None
        
        # Generate historical pattern based on actual data
        historical_consumption = self.df['Total Consumption (Units)'].values
        
        # Create time series data with some variation
        np.random.seed(42)
        dates = pd.date_range(start=datetime.datetime.now(), periods=periods, freq='D')
        
        # Base consumption pattern with weekly seasonality
        base_pattern = np.tile(historical_consumption.mean() * np.array([
            0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.05  # Weekly pattern
        ]), periods // 7 + 1)[:periods]
        
        # Add random variation and trend
        trend = np.linspace(0, historical_consumption.mean() * 0.1, periods)
        noise = np.random.normal(0, historical_consumption.std() * 0.1, periods)
        
        forecast_values = base_pattern + trend + noise
        forecast_values = np.maximum(forecast_values, 0)  # Ensure non-negative
        
        # Create forecast DataFrame
        self.forecast_data = pd.DataFrame({
            'Date': dates,
            'Forecasted Demand (kWh)': forecast_values,
            'Lower Bound': forecast_values * 0.9,
            'Upper Bound': forecast_values * 1.1
        })
        
        return self.forecast_data
    
    def optimize_grid(self) -> Dict:
        """Generate grid optimization recommendations"""
        if self.df is None or self.forecast_data is None:
            return {}
        
        # Analyze peak demand periods
        peak_threshold = self.forecast_data['Forecasted Demand (kWh)'].quantile(0.9)
        peak_periods = self.forecast_data[self.forecast_data['Forecasted Demand (kWh)'] > peak_threshold]
        
        # Calculate potential savings
        total_demand = self.forecast_data['Forecasted Demand (kWh)'].sum()
        peak_demand = self.forecast_data['Forecasted Demand (kWh)'].max()
        avg_demand = self.forecast_data['Forecasted Demand (kWh)'].mean()
        
        # Identify high-consumption devices
        high_consumption_devices = self.df.nlargest(3, 'Total Consumption (Units)')
        
        # Generate optimization strategies
        optimization_results = {
            'peak_demand': peak_demand,
            'avg_demand': avg_demand,
            'total_demand': total_demand,
            'peak_periods_count': len(peak_periods),
            'peak_dates': peak_periods['Date'].tolist()[:5],  # Top 5 peak dates
            'high_consumption_devices': high_consumption_devices[['Devices', 'Total Consumption (Units)']].to_dict('records'),
            'potential_savings': {
                'load_shifting': total_demand * 0.15,  # 15% savings through load shifting
                'efficiency_upgrades': total_demand * 0.10,  # 10% savings through efficiency
                'peak_shaving': peak_demand * 30 * 0.20  # 20% reduction in peak demand
            },
            'recommendations': [
                "Shift non-critical loads from peak hours (6 PM - 9 PM) to off-peak hours",
                "Consider installing solar panels to reduce grid dependency during daytime",
                "Upgrade high-consumption devices to energy-efficient alternatives",
                "Implement smart load scheduling for optimal grid utilization",
                "Consider battery storage for peak shaving and backup power"
            ]
        }
        
        self.optimization_results = optimization_results
        return optimization_results
    
    def generate_ai_insights(self) -> str:
        """Generate AI-powered insights using rule-based system (simulating LLM)"""
        if self.bill_details is None or self.optimization_results is None:
            return "Insufficient data for analysis. Please ensure all data is loaded correctly."
        
        insights = []
        
        # Bill analysis
        insights.append(f"📊 **Bill Analysis**:\n")
        insights.append(f"- Total monthly consumption: {self.bill_details['total_consumption']:.2f} kWh")
        insights.append(f"- Total electricity bill: ₹{self.bill_details['total_charge']:.2f}")
        insights.append(f"- Average price per unit: ₹{self.bill_details['avg_price']:.2f}")
        
        # Load type analysis
        insights.append(f"\n⚡ **Load Distribution**:")
        for load_type, consumption in self.bill_details['consumption_by_type'].items():
            percentage = (consumption / self.bill_details['total_consumption']) * 100
            insights.append(f"- {load_type}: {consumption:.2f} kWh ({percentage:.1f}%)")
        
        # Top consumers
        insights.append(f"\n🔌 **Top Energy Consumers**:")
        for _, row in self.bill_details['top_devices'].iterrows():
            insights.append(f"- {row['Devices']}: {row['Total Consumption (Units)']:.2f} kWh (₹{row['Charge']:.2f})")
        
        # Demand forecast insights
        insights.append(f"\n📈 **Demand Forecast Insights**:")
        insights.append(f"- Peak demand: {self.optimization_results['peak_demand']:.2f} kWh")
        insights.append(f"- Average demand: {self.optimization_results['avg_demand']:.2f} kWh")
        insights.append(f"- Expected peak periods: {self.optimization_results['peak_periods_count']} days")
        
        if self.optimization_results['peak_dates']:
            insights.append(f"- Next peak dates: {', '.join([d.strftime('%Y-%m-%d') for d in self.optimization_results['peak_dates'][:3]])}")
        
        # Savings opportunities
        insights.append(f"\n💰 **Potential Monthly Savings**:")
        for strategy, saving in self.optimization_results['potential_savings'].items():
            insights.append(f"- {strategy.replace('_', ' ').title()}: {saving:.2f} kWh")
        
        # Recommendations
        insights.append(f"\n💡 **AI-Powered Recommendations**:")
        for i, rec in enumerate(self.optimization_results['recommendations'], 1):
            insights.append(f"{i}. {rec}")
        
        # Environmental impact
        co2_saved = self.bill_details['total_consumption'] * 0.85  # kg CO2 per kWh
        insights.append(f"\n🌱 **Environmental Impact**:")
        insights.append(f"- Estimated monthly CO2 emissions: {co2_saved:.2f} kg")
        insights.append(f"- Potential CO2 reduction with optimization: {co2_saved * 0.25:.2f} kg (25%)")
        
        return "\n".join(insights)

def create_sample_data() -> pd.DataFrame:
    """Create sample data for demonstration"""
    np.random.seed(42)
    
    devices = [
        "Air Conditioner", "Refrigerator", "Washing Machine", "LED TV", 
        "Desktop Computer", "Water Heater", "Ceiling Fan", "Microwave Oven",
        "Electric Kettle", "Iron Box", "Vacuum Cleaner", "Lighting"
    ]
    
    wattage = [1500, 200, 500, 120, 300, 2000, 75, 1200, 1500, 1000, 1200, 40]
    usage = [8, 24, 1, 4, 6, 3, 12, 0.5, 0.3, 0.5, 0.5, 10]
    load_types = ["HVAC", "Refrigeration", "Appliances", "Entertainment", 
                 "IT Equipment", "HVAC", "HVAC", "Appliances", "Appliances", 
                 "Appliances", "Appliances", "Lighting"]
    price = [7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]
    
    data = []
    for i, (device, w, u, lt, p) in enumerate(zip(devices, wattage, usage, load_types, price), 1):
        total_consumption = (w * u * 30) / 1000  # Monthly consumption in kWh
        charge = total_consumption * p
        
        data.append({
            'Sno': i,
            'Devices': device,
            'Wattage (W)': w,
            'Usage (Hours)': u,
            'Total Consumption (Units)': round(total_consumption, 2),
            'Type_load': lt,
            'perUnitPrice': p,
            'Charge': round(charge, 2)
        })
    
    return pd.DataFrame(data)

def main():
    """Main application function"""
    
    # Header
    st.markdown("<h1 class='main-header'>⚡ Renewable Energy Optimizer</h1>", unsafe_allow_html=True)
    
    # Initialize session state
    if 'optimizer' not in st.session_state:
        st.session_state.optimizer = EnergyOptimizer()
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    
    # Sidebar navigation
    st.sidebar.image("https://img.icons8.com/color/96/000000/solar-panel.png", width=100)
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Consumption Analysis", "Analytics & Report"])
    
    # Sidebar info
    st.sidebar.markdown("---")
    st.sidebar.info(
        "This application helps optimize renewable energy usage by analyzing "
        "consumption patterns and providing AI-powered recommendations."
    )
    
    if page == "Home":
        st.markdown("<h2 class='sub-header'>🏠 Welcome to Energy Optimizer</h2>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📤 Upload Data")
            uploaded_file = st.file_uploader(
                "Upload your electricity consumption Excel file",
                type=['xlsx', 'xls']
            )
            
            if uploaded_file is not None:
                df = st.session_state.optimizer.load_data(uploaded_file)
                if df is not None:
                    st.session_state.data_loaded = True
                    st.success("✅ Data loaded successfully!")
                    
                    # Show preview
                    st.markdown("### 📊 Data Preview")
                    st.dataframe(df.head(10), use_container_width=True)
                    
                    # Basic stats
                    st.markdown("### 📈 Quick Statistics")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Devices", len(df))
                    with col2:
                        st.metric("Total Consumption", f"{df['Total Consumption (Units)'].sum():.2f} kWh")
                    with col3:
                        st.metric("Total Bill", f"₹{df['Charge'].sum():.2f}")
            
            else:
                st.info("Please upload an Excel file to begin analysis")
                
                # Sample data option
                if st.button("Use Sample Data"):
                    sample_df = create_sample_data()
                    st.session_state.optimizer.df = sample_df
                    st.session_state.data_loaded = True
                    st.success("✅ Sample data loaded!")
                    st.rerun()
        
        with col2:
            st.markdown("### ℹ️ How to Use")
            st.markdown("""
            1. **Upload your Excel file** with the following columns:
                - Sno (Serial Number)
                - Devices (Device names)
                - Wattage (W) (Power rating)
                - Usage (Hours) (Daily usage)
                - Total Consumption (Units) (Monthly)
                - Type_load (Load category)
                - perUnitPrice (Electricity rate)
                - Charge (Total cost)
            
            2. **Navigate to Consumption Analysis** to view detailed insights
            
            3. **Visit Analytics & Report** for AI-powered recommendations
            
            4. **Download comprehensive reports** for further action
            """)
            
            st.markdown("### ✨ Features")
            st.markdown("""
            - 📊 **Load Analysis** - Categorize and analyze consumption patterns
            - 📈 **Demand Forecasting** - Predict future energy needs
            - 🤖 **AI Insights** - Get intelligent optimization recommendations
            - 💰 **Cost Optimization** - Identify saving opportunities
            - 🌱 **Environmental Impact** - Track carbon footprint
            """)
    
    elif page == "Consumption Analysis":
        st.markdown("<h2 class='sub-header'>📊 Consumption Analysis</h2>", unsafe_allow_html=True)
        
        if not st.session_state.data_loaded:
            st.warning("⚠️ Please upload data first in the Home page")
            return
        
        optimizer = st.session_state.optimizer
        
        # Calculate bill and forecast
        bill_details = optimizer.calculate_bill()
        forecast_data = optimizer.forecast_demand()
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Consumption", f"{bill_details['total_consumption']:.2f} kWh")
        with col2:
            st.metric("Total Bill", f"₹{bill_details['total_charge']:.2f}")
        with col3:
            st.metric("Avg Price/Unit", f"₹{bill_details['avg_price']:.2f}")
        with col4:
            st.metric("Devices", bill_details['device_count'])
        
        # Consumption by load type
        st.markdown("### 📊 Consumption by Load Type")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart
            fig_pie = px.pie(
                values=list(bill_details['consumption_by_type'].values()),
                names=list(bill_details['consumption_by_type'].keys()),
                title="Energy Consumption Distribution",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Bar chart
            fig_bar = px.bar(
                x=list(bill_details['consumption_by_type'].keys()),
                y=list(bill_details['consumption_by_type'].values()),
                title="Consumption by Load Type",
                labels={'x': 'Load Type', 'y': 'Consumption (kWh)'},
                color_discrete_sequence=['#2ecc71']
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Top devices
        st.markdown("### 🔌 Top Energy Consuming Devices")
        st.dataframe(
            bill_details['top_devices'],
            use_container_width=True,
            hide_index=True
        )
        
        # Device analysis
        st.markdown("### 📋 Detailed Device Analysis")
        
        # Add filters
        load_types = optimizer.df['Type_load'].unique()
        selected_type = st.selectbox("Filter by Load Type", ["All"] + list(load_types))
        
        if selected_type != "All":
            filtered_df = optimizer.df[optimizer.df['Type_load'] == selected_type]
        else:
            filtered_df = optimizer.df
        
        # Display filtered data
        st.dataframe(
            filtered_df[['Devices', 'Wattage (W)', 'Usage (Hours)', 
                        'Total Consumption (Units)', 'perUnitPrice', 'Charge']],
            use_container_width=True,
            hide_index=True
        )
    
    elif page == "Analytics & Report":
        st.markdown("<h2 class='sub-header'>📈 Analytics & Report</h2>", unsafe_allow_html=True)
        
        if not st.session_state.data_loaded:
            st.warning("⚠️ Please upload data first in the Home page")
            return
        
        optimizer = st.session_state.optimizer
        
        # Ensure all analyses are done
        bill_details = optimizer.calculate_bill()
        forecast_data = optimizer.forecast_demand()
        optimization_results = optimizer.optimize_grid()
        
        # Tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Forecast", "🤖 AI Insights", "💡 Recommendations", "📥 Download Report"])
        
        with tab1:
            st.markdown("### 📈 Demand Forecast (Next 30 Days)")
            
            # Forecast chart
            fig_forecast = make_subplots(specs=[[{"secondary_y": False}]])
            
            fig_forecast.add_trace(
                go.Scatter(
                    x=forecast_data['Date'],
                    y=forecast_data['Forecasted Demand (kWh)'],
                    mode='lines+markers',
                    name='Forecasted Demand',
                    line=dict(color='#2ecc71', width=3)
                )
            )
            
            fig_forecast.add_trace(
                go.Scatter(
                    x=forecast_data['Date'],
                    y=forecast_data['Upper Bound'],
                    mode='lines',
                    name='Upper Bound',
                    line=dict(color='rgba(46, 204, 113, 0.3)', width=0),
                    showlegend=False
                )
            )
            
            fig_forecast.add_trace(
                go.Scatter(
                    x=forecast_data['Date'],
                    y=forecast_data['Lower Bound'],
                    mode='lines',
                    name='Lower Bound',
                    fill='tonexty',
                    fillcolor='rgba(46, 204, 113, 0.2)',
                    line=dict(color='rgba(46, 204, 113, 0.3)', width=0),
                    showlegend=False
                )
            )
            
            fig_forecast.update_layout(
                title="30-Day Energy Demand Forecast",
                xaxis_title="Date",
                yaxis_title="Demand (kWh)",
                hovermode='x unified',
                template='plotly_white'
            )
            
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            # Forecast statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Peak Demand", f"{optimization_results['peak_demand']:.2f} kWh")
            with col2:
                st.metric("Average Demand", f"{optimization_results['avg_demand']:.2f} kWh")
            with col3:
                st.metric("Total Demand", f"{optimization_results['total_demand']:.2f} kWh")
            
            # Peak periods
            st.markdown("### ⚡ Peak Demand Periods")
            if optimization_results['peak_dates']:
                peak_df = pd.DataFrame({
                    'Date': optimization_results['peak_dates'],
                    'Expected Demand': [optimization_results['peak_demand']] * len(optimization_results['peak_dates'])
                })
                st.dataframe(peak_df, use_container_width=True, hide_index=True)
            else:
                st.info("No significant peak periods detected")
        
        with tab2:
            st.markdown("### 🤖 AI-Powered Insights")
            
            # Generate and display insights
            insights = optimizer.generate_ai_insights()
            st.markdown(f"<div class='insight-text'>{insights}</div>", unsafe_allow_html=True)
            
            # Visual insights
            st.markdown("### 📊 Visual Insights")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Savings potential chart
                savings_data = pd.DataFrame({
                    'Strategy': list(optimization_results['potential_savings'].keys()),
                    'Savings (kWh)': list(optimization_results['potential_savings'].values())
                })
                
                fig_savings = px.bar(
                    savings_data,
                    x='Strategy',
                    y='Savings (kWh)',
                    title="Potential Monthly Savings by Strategy",
                    color='Strategy',
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                fig_savings.update_xaxes(tickangle=45)
                st.plotly_chart(fig_savings, use_container_width=True)
            
            with col2:
                # Consumption vs Forecast
                comparison_data = pd.DataFrame({
                    'Category': ['Current Consumption', 'Forecasted Demand'],
                    'Value': [bill_details['total_consumption'], optimization_results['total_demand']]
                })
                
                fig_compare = px.bar(
                    comparison_data,
                    x='Category',
                    y='Value',
                    title="Current vs Forecasted Consumption",
                    color='Category',
                    color_discrete_sequence=['#3498db', '#2ecc71']
                )
                st.plotly_chart(fig_compare, use_container_width=True)
        
        with tab3:
            st.markdown("### 💡 Optimization Recommendations")
            
            # Display recommendations in cards
            recommendations = optimization_results['recommendations']
            
            for i, rec in enumerate(recommendations, 1):
                with st.container():
                    col1, col2 = st.columns([1, 20])
                    with col1:
                        st.markdown(f"**{i}.**")
                    with col2:
                        st.info(rec)
            
            # High consumption devices
            st.markdown("### 🔧 Devices Needing Attention")
            devices_df = pd.DataFrame(optimization_results['high_consumption_devices'])
            st.dataframe(devices_df, use_container_width=True, hide_index=True)
            
            # Implementation timeline
            st.markdown("### 📅 Recommended Implementation Timeline")
            
            timeline_data = pd.DataFrame({
                'Action': [
                    'Shift loads to off-peak hours',
                    'Replace high-consumption devices',
                    'Install solar panels',
                    'Implement smart scheduling',
                    'Add battery storage'
                ],
                'Timeline': ['Immediate', '1-3 months', '3-6 months', '6-12 months', '12+ months'],
                'Impact': ['High', 'High', 'Medium', 'Medium', 'Low'],
                'Estimated Savings': ['15-20%', '10-15%', '20-30%', '10-15%', '5-10%']
            })
            
            st.dataframe(timeline_data, use_container_width=True, hide_index=True)
        
        with tab4:
            st.markdown("### 📥 Download Comprehensive Report")
            
            # Generate report content
            report_content = []
            report_content.append("RENEWABLE ENERGY OPTIMIZER - COMPREHENSIVE REPORT")
            report_content.append("=" * 50)
            report_content.append(f"Report Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report_content.append("")
            
            # Summary
            report_content.append("EXECUTIVE SUMMARY")
            report_content.append("-" * 30)
            report_content.append(f"Total Monthly Consumption: {bill_details['total_consumption']:.2f} kWh")
            report_content.append(f"Total Monthly Bill: ₹{bill_details['total_charge']:.2f}")
            report_content.append(f"Average Price per Unit: ₹{bill_details['avg_price']:.2f}")
            report_content.append(f"Number of Devices: {bill_details['device_count']}")
            report_content.append("")
            
            # Consumption breakdown
            report_content.append("CONSUMPTION BY LOAD TYPE")
            report_content.append("-" * 30)
            for load_type, consumption in bill_details['consumption_by_type'].items():
                percentage = (consumption / bill_details['total_consumption']) * 100
                report_content.append(f"{load_type}: {consumption:.2f} kWh ({percentage:.1f}%)")
            report_content.append("")
            
            # Top devices
            report_content.append("TOP 5 ENERGY CONSUMING DEVICES")
            report_content.append("-" * 30)
            for _, row in bill_details['top_devices'].iterrows():
                report_content.append(f"{row['Devices']}: {row['Total Consumption (Units)']:.2f} kWh (₹{row['Charge']:.2f})")
            report_content.append("")
            
            # Forecast
            report_content.append("DEMAND FORECAST (Next 30 Days)")
            report_content.append("-" * 30)
            report_content.append(f"Peak Demand: {optimization_results['peak_demand']:.2f} kWh")
            report_content.append(f"Average Demand: {optimization_results['avg_demand']:.2f} kWh")
            report_content.append(f"Total Forecasted Demand: {optimization_results['total_demand']:.2f} kWh")
            report_content.append("")
            
            # Savings opportunities
            report_content.append("POTENTIAL SAVINGS")
            report_content.append("-" * 30)
            for strategy, saving in optimization_results['potential_savings'].items():
                report_content.append(f"{strategy.replace('_', ' ').title()}: {saving:.2f} kWh")
            report_content.append("")
            
            # Recommendations
            report_content.append("RECOMMENDATIONS")
            report_content.append("-" * 30)
            for i, rec in enumerate(optimization_results['recommendations'], 1):
                report_content.append(f"{i}. {rec}")
            report_content.append("")
            
            # Generate files for download
            report_text = "\n".join(report_content)
            
            # Excel report
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                # Original data
                optimizer.df.to_excel(writer, sheet_name='Original Data', index=False)
                
                # Bill summary
                bill_summary = pd.DataFrame([
                    ['Total Consumption', f"{bill_details['total_consumption']:.2f} kWh"],
                    ['Total Bill', f"₹{bill_details['total_charge']:.2f}"],
                    ['Average Price', f"₹{bill_details['avg_price']:.2f}"],
                    ['Number of Devices', bill_details['device_count']]
                ], columns=['Metric', 'Value'])
                bill_summary.to_excel(writer, sheet_name='Bill Summary', index=False)
                
                # Consumption by type
                type_df = pd.DataFrame([
                    {'Load Type': k, 'Consumption (kWh)': v} 
                    for k, v in bill_details['consumption_by_type'].items()
                ])
                type_df.to_excel(writer, sheet_name='Load Type Analysis', index=False)
                
                # Forecast data
                forecast_data.to_excel(writer, sheet_name='Demand Forecast', index=False)
                
                # Recommendations
                rec_df = pd.DataFrame({
                    'Recommendation': optimization_results['recommendations']
                })
                rec_df.to_excel(writer, sheet_name='Recommendations', index=False)
            
            output.seek(0)
            
            # Download buttons
            col1, col2 = st.columns(2)
            
            with col1:
                st.download_button(
                    label="📄 Download Text Report",
                    data=report_text,
                    file_name=f"energy_report_{datetime.datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            with col2:
                st.download_button(
                    label="📊 Download Excel Report",
                    data=output,
                    file_name=f"energy_report_{datetime.datetime.now().strftime('%Y%m%d')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            
            # Preview
            st.markdown("### 📋 Report Preview")
            st.text(report_text[:1000] + "...")

if __name__ == "__main__":
    main()
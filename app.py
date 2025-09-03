import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import itertools

# Configure page
st.set_page_config(
    page_title="Medical Code Similarity Finder",
    page_icon="🏥",
    layout="wide"
)

@st.cache_data
def load_data():
    """Load and preprocess the parquet file with caching for better performance"""
    try:
        df = pd.read_parquet("models/sap_codes_with_vectors.parquet", engine="fastparquet")
        # Ensure vectors are numpy arrays
        df["vector"] = df["vector"].apply(lambda x: np.array(x) if not isinstance(x, np.ndarray) else x)
        return df
    except FileNotFoundError:
        st.error("❌ Could not find 'codes_with_vectors.parquet'. Please ensure the file is in the correct directory.")
        return None
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        return None

def find_similar_codes(df, input_code, num_results=10, similarity_threshold=0.0):
    """Find similar codes with improved error handling and filtering"""
    if input_code not in df["code"].values:
        return None, "Code not found in database"
    
    # Get input code row
    input_row = df[df["code"] == input_code].iloc[0]
    input_vector = input_row["vector"].reshape(1, -1)
    
    # Compute cosine similarity for all vectors at once (more efficient)
    all_vectors = np.vstack(df["vector"].values)
    similarities = cosine_similarity(all_vectors, input_vector).flatten()
    
    # Add similarity scores to dataframe
    df_copy = df.copy()
    df_copy["similarity"] = similarities
    
    # Filter by similarity threshold and sort
    results = df_copy[df_copy["similarity"] >= similarity_threshold]
    results = results.sort_values("similarity", ascending=False).head(num_results)
    
    return results, input_row

def compare_codes(df, code_list):
    """Compare multiple codes against each other"""
    # Validate all codes exist
    missing_codes = [code for code in code_list if code not in df["code"].values]
    if missing_codes:
        return None, f"Codes not found in database: {', '.join(missing_codes)}"
    
    # Get code data
    code_data = df[df["code"].isin(code_list)].copy()
    code_data = code_data.set_index("code").loc[code_list].reset_index()  # Preserve order
    
    # Calculate pairwise similarities
    vectors = np.vstack(code_data["vector"].values)
    similarity_matrix = cosine_similarity(vectors)
    
    # Create similarity dataframe
    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=code_data["code"],
        columns=code_data["code"]
    )
    
    # Create pairwise comparison results
    comparisons = []
    for i, code1 in enumerate(code_list):
        for j, code2 in enumerate(code_list):
            if i < j:  # Only upper triangle to avoid duplicates
                comparisons.append({
                    "code_1": code1,
                    "code_2": code2,
                    "description_1": code_data.iloc[i]["description"],
                    "description_2": code_data.iloc[j]["description"],
                    "type_1": code_data.iloc[i]["type"],
                    "type_2": code_data.iloc[j]["type"],
                    "similarity": similarity_matrix[i, j]
                })
    
    comparison_df = pd.DataFrame(comparisons)
    
    return {
        "similarity_matrix": similarity_df,
        "code_data": code_data,
        "pairwise_comparisons": comparison_df
    }, None

def create_similarity_chart(results, input_code):
    """Create an interactive bar chart of similarity scores"""
    fig = px.bar(
        results.head(10), 
        x="similarity", 
        y="code",
        orientation='h',
        title=f"Top 10 Most Similar Codes to {input_code}",
        labels={"similarity": "Cosine Similarity", "code": "Code"},
        color="similarity",
        color_continuous_scale="viridis",
        hover_data=["description", "type"]
    )
    
    fig.update_layout(
        height=500,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    return fig

def create_comparison_heatmap(similarity_matrix):
    """Create a heatmap for code comparison"""
    fig = px.imshow(
        similarity_matrix.values,
        x=similarity_matrix.columns,
        y=similarity_matrix.index,
        color_continuous_scale="viridis",
        title="Code Similarity Matrix",
        labels=dict(color="Similarity Score")
    )
    
    # Add text annotations
    for i in range(len(similarity_matrix)):
        for j in range(len(similarity_matrix.columns)):
            fig.add_annotation(
                x=j, y=i,
                text=f"{similarity_matrix.iloc[i, j]:.3f}",
                showarrow=False,
                font=dict(color="white" if similarity_matrix.iloc[i, j] < 0.5 else "black")
            )
    
    fig.update_layout(height=400)
    return fig

def create_comparison_network(comparison_data):
    """Create a network-style visualization of code similarities"""
    similarity_matrix = comparison_data["similarity_matrix"]
    code_data = comparison_data["code_data"]
    
    # Create network plot
    fig = go.Figure()
    
    # Add nodes (codes)
    codes = similarity_matrix.index.tolist()
    n_codes = len(codes)
    
    # Position codes in a circle
    import math
    angles = [2 * math.pi * i / n_codes for i in range(n_codes)]
    x_pos = [math.cos(angle) for angle in angles]
    y_pos = [math.sin(angle) for angle in angles]
    
    # Add edges (similarities)
    edge_x = []
    edge_y = []
    edge_info = []
    
    for i in range(n_codes):
        for j in range(i + 1, n_codes):
            similarity = similarity_matrix.iloc[i, j]
            if similarity > 0.1:  # Only show significant similarities
                edge_x.extend([x_pos[i], x_pos[j], None])
                edge_y.extend([y_pos[i], y_pos[j], None])
                edge_info.append(f"{codes[i]} ↔ {codes[j]}: {similarity:.3f}")
    
    # Plot edges
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=2, color='gray'),
        hoverinfo='none',
        mode='lines'
    ))
    
    # Plot nodes
    hover_text = [f"{code}<br>{code_data[code_data['code']==code]['description'].iloc[0]}" 
                  for code in codes]
    
    fig.add_trace(go.Scatter(
        x=x_pos, y=y_pos,
        mode='markers+text',
        marker=dict(size=20, color='lightblue', line=dict(width=2, color='darkblue')),
        text=codes,
        textposition="middle center",
        hovertext=hover_text,
        hoverinfo='text'
    ))
    
    fig.update_layout(
        title="Code Similarity Network",
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=500
    )
    
    return fig

def create_type_distribution_chart(results):
    """Create a pie chart showing distribution of code types in results"""
    type_counts = results["type"].value_counts()
    
    fig = px.pie(
        values=type_counts.values,
        names=type_counts.index,
        title="Distribution of Code Types in Similar Results"
    )
    
    return fig

# Main app
def main():
    st.title("🏥 Medical Code Similarity Finder")
    st.markdown("""
    **Find similar medical codes based on semantic vector similarity**
    
    Choose between finding similar codes for a single code or comparing multiple codes against each other.
    """)
    
    # Load data
    df = load_data()
    if df is None:
        st.stop()
    
    # Main mode selection
    mode = st.radio(
        "Choose analysis mode:",
        ["🔍 Find Similar Codes", "⚖️ Compare Multiple Codes"],
        horizontal=True
    )
    
    # Sidebar for controls
    with st.sidebar:
        st.header("⚙️ Settings")
        
        if mode == "🔍 Find Similar Codes":
            # Number of results
            num_results = st.slider(
                "Number of results to show:",
                min_value=5,
                max_value=5000,
                value=10,
                step=5
            )
            
            # Similarity threshold
            similarity_threshold = st.slider(
                "Minimum similarity threshold:",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05
            )
        
        # Code type filter
        code_types = df["type"].unique()
        selected_types = st.multiselect(
            "Filter by code type:",
            options=code_types,
            default=code_types
        )
        
        # Dataset info
        st.header("📊 Dataset Info")
        st.metric("Total Codes", len(df))
        st.write("**Code Types:**")
        type_counts = df["type"].value_counts()
        for code_type, count in type_counts.items():
            st.write(f"- {code_type}: {count:,}")
    
    # Filter dataframe by selected types
    if selected_types:
        df_filtered = df[df["type"].isin(selected_types)]
    else:
        df_filtered = df
        st.warning("⚠️ No code types selected. Please select at least one type from the sidebar.")
        st.stop()
    
    if mode == "🔍 Find Similar Codes":
        # Original single code similarity search
        col1, col2 = st.columns([2, 1])
        
        with col1:
            input_code = st.text_input(
                "Enter a medical code:",
                placeholder="e.g., I10 or 00100",
                help="Enter a diagnosis (dx) or procedure (px) code"
            )
        
        with col2:
            # Search suggestions
            if input_code and len(input_code) >= 2:
                matching_codes = df_filtered[df_filtered["code"].str.contains(input_code.upper(), case=False, na=False)]
                if not matching_codes.empty:
                    st.write("**Suggestions:**")
                    for _, row in matching_codes.head(5).iterrows():
                        st.write(f"• {row['code']} ({row['type']})")
        
        # Process search
        if input_code:
            input_code = input_code.upper().strip()
            
            with st.spinner("🔍 Finding similar codes..."):
                results, input_row_or_error = find_similar_codes(
                    df_filtered, 
                    input_code, 
                    num_results, 
                    similarity_threshold
                )
            
            if results is None:
                st.error(f"❌ {input_row_or_error}")
                
                # Show similar codes as suggestions
                partial_matches = df_filtered[df_filtered["code"].str.contains(input_code[:3] if len(input_code) >= 3 else input_code, case=False, na=False)]
                if not partial_matches.empty:
                    st.info("💡 Did you mean one of these codes?")
                    suggestion_df = partial_matches[["code", "description", "type"]].head(10)
                    st.dataframe(suggestion_df, use_container_width=True)
            else:
                input_row = input_row_or_error
                
                # Display input code info
                st.success(f"✅ Found code: **{input_code}** ({input_row['type']})")
                st.info(f"**Description:** {input_row['description']}")
                
                # Results section
                st.subheader(f"🎯 Most Similar Codes (Top {len(results)})")
                
                # Create tabs for different views
                tab1, tab2, tab3 = st.tabs(["📋 Table View", "📊 Similarity Chart", "📈 Analytics"])
                
                with tab1:
                    # Format results for display
                    display_results = results.copy()
                    display_results["similarity"] = display_results["similarity"].round(4)
                    display_results["rank"] = range(1, len(display_results) + 1)
                    
                    # Reorder columns
                    display_columns = ["rank", "code", "description", "type", "similarity"]
                    st.dataframe(
                        display_results[display_columns],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "rank": st.column_config.NumberColumn("Rank", width="small"),
                            "code": st.column_config.TextColumn("Code", width="small"),
                            "description": st.column_config.TextColumn("Description"),
                            "type": st.column_config.TextColumn("Type", width="small"),
                            "similarity": st.column_config.ProgressColumn(
                                "Similarity",
                                min_value=0,
                                max_value=1,
                                format="%.4f"
                            )
                        }
                    )
                    
                    # Download button
                    csv = display_results[display_columns].to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name=f"similar_codes_{input_code}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                
                with tab2:
                    if len(results) > 1:
                        fig = create_similarity_chart(results, input_code)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Not enough results to create a meaningful chart.")
                
                with tab3:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Statistics
                        st.metric("Average Similarity", f"{results['similarity'].mean():.4f}")
                        st.metric("Highest Similarity", f"{results['similarity'].max():.4f}")
                        st.metric("Lowest Similarity", f"{results['similarity'].min():.4f}")
                    
                    with col2:
                        if len(results["type"].unique()) > 1:
                            fig_pie = create_type_distribution_chart(results)
                            st.plotly_chart(fig_pie, use_container_width=True)
                    
                    # Similarity distribution histogram
                    if len(results) > 5:
                        fig_hist = px.histogram(
                            results,
                            x="similarity",
                            title="Distribution of Similarity Scores",
                            nbins=min(20, len(results))
                        )
                        st.plotly_chart(fig_hist, use_container_width=True)
    
    else:  # Compare Multiple Codes mode
        st.subheader("⚖️ Compare Multiple Medical Codes")
        st.markdown("Enter multiple codes to compare their semantic similarities with each other.")
        
        # Code input methods
        input_method = st.radio(
            "How would you like to input codes?",
            ["📝 Manual Entry", "📋 Paste List"],
            horizontal=True
        )
        
        codes_to_compare = []
        
        if input_method == "📝 Manual Entry":
            col1, col2 = st.columns([3, 1])
            
            with col1:
                # Initialize session state for codes
                if "comparison_codes" not in st.session_state:
                    st.session_state.comparison_codes = []
                
                new_code = st.text_input(
                    "Enter a medical code to add:",
                    placeholder="e.g., I10",
                    key="new_code_input"
                )
                
            with col2:
                if st.button("➕ Add Code", type="primary"):
                    if new_code:
                        new_code = new_code.upper().strip()
                        if new_code not in st.session_state.comparison_codes:
                            if new_code in df_filtered["code"].values:
                                st.session_state.comparison_codes.append(new_code)
                                st.success(f"Added: {new_code}")
                                # Clear the input
                                st.rerun()
                            else:
                                st.error(f"Code '{new_code}' not found in database")
                        else:
                            st.warning(f"Code '{new_code}' already added")
            
            # Display current codes
            if st.session_state.comparison_codes:
                st.write("**Current codes to compare:**")
                for i, code in enumerate(st.session_state.comparison_codes):
                    col1, col2, col3 = st.columns([2, 4, 1])
                    with col1:
                        st.write(f"• {code}")
                    with col2:
                        code_info = df_filtered[df_filtered["code"] == code].iloc[0]
                        st.write(f"{code_info['description']} ({code_info['type']})")
                    with col3:
                        if st.button("🗑️", key=f"remove_{i}", help="Remove this code"):
                            st.session_state.comparison_codes.remove(code)
                            st.rerun()
                
                codes_to_compare = st.session_state.comparison_codes.copy()
                
                if st.button("🗑️ Clear All"):
                    st.session_state.comparison_codes = []
                    st.rerun()
        
        else:  # Paste List mode
            codes_text = st.text_area(
                "Paste codes (one per line or comma-separated):",
                placeholder="I10\nE11\n00100\n\nOr: I10, E11, 00100",
                height=100
            )
            
            if codes_text:
                # Parse codes
                import re
                codes_raw = re.split(r'[,\n\r]+', codes_text)
                codes_to_compare = [code.strip().upper() for code in codes_raw if code.strip()]
                
                # Show parsed codes
                st.write(f"**Parsed {len(codes_to_compare)} codes:**")
                valid_codes = []
                invalid_codes = []
                
                for code in codes_to_compare:
                    if code in df_filtered["code"].values:
                        valid_codes.append(code)
                        code_info = df_filtered[df_filtered["code"] == code].iloc[0]
                        st.success(f"✅ {code}: {code_info['description']} ({code_info['type']})")
                    else:
                        invalid_codes.append(code)
                        st.error(f"❌ {code}: Not found in database")
                
                codes_to_compare = valid_codes
                
                if invalid_codes:
                    st.warning(f"⚠️ {len(invalid_codes)} invalid codes will be ignored")
        
        # Perform comparison
        if len(codes_to_compare) >= 2:
            st.write(f"**Ready to compare {len(codes_to_compare)} codes**")
            
            if st.button("🔄 Compare Codes", type="primary"):
                with st.spinner("🔍 Comparing codes..."):
                    comparison_results, error = compare_codes(df_filtered, codes_to_compare)
                
                if comparison_results is None:
                    st.error(f"❌ {error}")
                else:
                    st.success("✅ Comparison completed!")
                    
                    # Display results in tabs
                    tab1, tab2, tab3, tab4 = st.tabs(["📊 Similarity Matrix", "📋 Pairwise Comparisons", "🕸️ Network View", "📈 Analytics"])
                    
                    with tab1:
                        st.subheader("Similarity Matrix")
                        
                        # Show heatmap
                        fig_heatmap = create_comparison_heatmap(comparison_results["similarity_matrix"])
                        st.plotly_chart(fig_heatmap, use_container_width=True)
                        
                        # Show raw matrix
                        st.subheader("Raw Similarity Values")
                        similarity_display = comparison_results["similarity_matrix"].round(4)
                        st.dataframe(similarity_display, use_container_width=True)
                    
                    with tab2:
                        st.subheader("Pairwise Comparisons")
                        
                        if not comparison_results["pairwise_comparisons"].empty:
                            pairwise_df = comparison_results["pairwise_comparisons"].copy()
                            pairwise_df["similarity"] = pairwise_df["similarity"].round(4)
                            pairwise_df = pairwise_df.sort_values("similarity", ascending=False)
                            
                            st.dataframe(
                                pairwise_df,
                                use_container_width=True,
                                hide_index=True,
                                column_config={
                                    "similarity": st.column_config.ProgressColumn(
                                        "Similarity",
                                        min_value=0,
                                        max_value=1,
                                        format="%.4f"
                                    )
                                }
                            )
                            
                            # Download button
                            csv = pairwise_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Comparisons as CSV",
                                data=csv,
                                file_name=f"code_comparison_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv"
                            )
                        else:
                            st.info("No pairwise comparisons available.")
                    
                    with tab3:
                        st.subheader("Code Similarity Network")
                        
                        if len(codes_to_compare) <= 20:  # Limit for readability
                            fig_network = create_comparison_network(comparison_results)
                            st.plotly_chart(fig_network, use_container_width=True)
                        else:
                            st.warning("Too many codes for network visualization. Please use fewer than 20 codes.")
                    
                    with tab4:
                        st.subheader("Comparison Analytics")
                        
                        # Summary statistics
                        similarities = comparison_results["similarity_matrix"].values
                        # Remove diagonal (self-similarities)
                        similarities_no_diag = similarities[~np.eye(similarities.shape[0], dtype=bool)]
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Average Similarity", f"{similarities_no_diag.mean():.4f}")
                        with col2:
                            st.metric("Highest Similarity", f"{similarities_no_diag.max():.4f}")
                        with col3:
                            st.metric("Lowest Similarity", f"{similarities_no_diag.min():.4f}")
                        
                        # Similarity distribution
                        fig_dist = px.histogram(
                            x=similarities_no_diag,
                            title="Distribution of Pairwise Similarities",
                            labels={"x": "Similarity Score", "y": "Frequency"},
                            nbins=min(20, len(similarities_no_diag))
                        )
                        st.plotly_chart(fig_dist, use_container_width=True)
                        
                        # Most and least similar pairs
                        if not comparison_results["pairwise_comparisons"].empty:
                            pairwise_sorted = comparison_results["pairwise_comparisons"].sort_values("similarity", ascending=False)
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.subheader("Most Similar Pairs")
                                top_pairs = pairwise_sorted.head(3)
                                for _, row in top_pairs.iterrows():
                                    st.write(f"**{row['code_1']} ↔ {row['code_2']}**: {row['similarity']:.4f}")
                            
                            with col2:
                                st.subheader("Least Similar Pairs")
                                bottom_pairs = pairwise_sorted.tail(3)
                                for _, row in bottom_pairs.iterrows():
                                    st.write(f"**{row['code_1']} ↔ {row['code_2']}**: {row['similarity']:.4f}")
        
        elif len(codes_to_compare) == 1:
            st.info("Add at least one more code to perform comparison.")
        else:
            st.info("Add at least 2 codes to start comparison.")

if __name__ == "__main__":
    main()
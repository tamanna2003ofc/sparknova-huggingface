import os
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from langchain_groq import ChatGroq
from prompts import ENHANCED_SYSTEM_PROMPT, get_chart_prompt, validate_plot_spec, INSIGHTS_SYSTEM_PROMPT, get_insights_prompt, validate_ai_response, final_plot_validation

GROQ_API_KEY = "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"

def initialize_llm():
    try:
        os.environ["GROQ_API_KEY"] = GROQ_API_KEY
        llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY, temperature=0.0)
        return llm
    except:
        return None

def parse_plan(raw_text):
    txt = raw_text.strip().replace("```json", "").replace("```", "").strip()
    try:
        start = txt.index("{")
        end = txt.rindex("}") + 1
        plan = json.loads(txt[start:end])
        plan.setdefault("type", "analysis")
        plan.setdefault("operations", [])
        plan.setdefault("plot", None)
        plan.setdefault("narrative", "")
        plan.setdefault("insights_needed", False)
        return plan
    except Exception as e:
        return {
            "type": "error",
            "operations": [],
            "plot": None,
            "narrative": f"Error parsing response: {str(e)}",
            "insights_needed": False
        }

def execute_plan(df, plan):
    dfw = df.copy()
    describe_stats = {}

    try:
        for op in plan.get("operations", []):
            optype = op.get("op", "").lower()

            if optype == "describe":
                cols = op.get("columns", [])
                for col in cols:
                    if col in dfw.columns:
                        stats = dfw[col].describe()
                        describe_stats[col] = stats

            elif optype == "groupby":
                cols = op.get("columns", [])
                agg_col = op.get("agg_col")
                agg_func = op.get("agg_func", "count")

                if cols and all(c in dfw.columns for c in cols):
                    if agg_func == "count" or not agg_col:
                        dfw = dfw.groupby(cols).size().reset_index(name="count")
                    else:
                        if agg_col in dfw.columns:
                            result_col = f"{agg_func}_{agg_col}"
                            dfw = dfw.groupby(cols)[agg_col].agg(agg_func).reset_index(name=result_col)

            elif optype == "filter":
                expr = op.get("expr", "")
                column = op.get("column")
                value = op.get("value")
                
                if expr:
                    try:
                        dfw = dfw.query(expr)
                    except Exception:
                        # If query fails, try alternative filtering methods
                        if column and column in dfw.columns and value:
                            if dfw[column].dtype == 'object':
                                dfw = dfw[dfw[column].str.contains(str(value), case=False, na=False)]
                            else:
                                dfw = dfw[dfw[column] == value]
                elif column and column in dfw.columns and value:
                    if dfw[column].dtype == 'object':
                        dfw = dfw[dfw[column].str.contains(str(value), case=False, na=False)]
                    else:
                        dfw = dfw[dfw[column] == value]

            elif optype == "calculate":
                expr = op.get("expr", "")
                new_col = op.get("new_col", "Calculated")
                if expr:
                    try:
                        dfw[new_col] = dfw.eval(expr)
                    except:
                        if "std" in expr:
                            for col in dfw.select_dtypes(include=[np.number]).columns:
                                if col in expr:
                                    dfw[new_col] = dfw[col].std()
                                    break
                        elif "mean" in expr:
                            for col in dfw.select_dtypes(include=[np.number]).columns:
                                if col in expr:
                                    dfw[new_col] = dfw[col].mean()
                                    break
                        else:
                            pass

            elif optype == "count":
                column = op.get("column")
                value = op.get("value")
                if column and column in dfw.columns:
                    if value:
                        # Handle both string and numeric columns dynamically
                        if dfw[column].dtype == 'object':
                            count_result = dfw[column].str.contains(str(value), case=False, na=False).sum()
                        else:
                            count_result = (dfw[column] == value).sum()
                        describe_stats[f"count_{column}_{value}"] = count_result
                    else:
                        # Show all unique values with their counts
                        count_result = dfw[column].value_counts()
                        describe_stats[f"values_{column}"] = count_result

        return dfw, describe_stats
    except Exception as e:
        raise Exception(f"Execution error: {str(e)}")

def create_chart(df, selected_columns=None, chart_type="bar", title=None):
    try:
        if selected_columns and len(selected_columns) >= 2:
            x_col, y_col = selected_columns[0], selected_columns[1]
            if x_col in df.columns and y_col in df.columns:
                if chart_type == "scatter":
                    fig = px.scatter(df.head(100), x=x_col, y=y_col, title=title or f"{y_col} vs {x_col}")
                elif chart_type == "line":
                    fig = px.line(df.head(50), x=x_col, y=y_col, title=title or f"{y_col} over {x_col}", markers=True)
                else:
                    fig = px.bar(df.head(50), x=x_col, y=y_col, title=title or f"{y_col} by {x_col}")
                fig.update_layout(width=900, height=500)
                return fig
        if selected_columns and len(selected_columns) == 1:
            col = selected_columns[0]
            if col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    fig = px.histogram(df, x=col, title=f"Distribution of {col}")
                else:
                    value_counts = df[col].value_counts().head(10)
                    fig = px.bar(x=value_counts.index, y=value_counts.values, title=f"Top Values in {col}")
                fig.update_layout(width=900, height=500)
                return fig
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            fig = px.scatter(df.head(100), x=numeric_cols[0], y=numeric_cols[1], title=f"{numeric_cols[1]} vs {numeric_cols[0]}")
        elif len(categorical_cols) > 0 and len(numeric_cols) > 0:
            fig = px.bar(df.head(50), x=categorical_cols[0], y=numeric_cols[0], title=f"{numeric_cols[0]} by {categorical_cols[0]}")
        elif len(categorical_cols) > 0:
            value_counts = df[categorical_cols[0]].value_counts().head(10)
            fig = px.pie(values=value_counts.values, names=value_counts.index, title=f"Distribution of {categorical_cols[0]}")
        elif len(numeric_cols) > 0:
            fig = px.histogram(df, x=numeric_cols[0], title=f"Distribution of {numeric_cols[0]}")
        else:
            return None
        fig.update_layout(width=900, height=500)
        return fig
    except:
        return None

def find_column(df, col_name):
    """Find a column in DataFrame with fuzzy matching (case-insensitive, handles spaces/underscores)"""
    if not col_name:
        return None
    
    # Exact match first
    if col_name in df.columns:
        return col_name
    
    # Normalize the search term
    search_term = col_name.lower().replace('_', '').replace(' ', '')
    
    # Try fuzzy matching
    for col in df.columns:
        normalized_col = str(col).lower().replace('_', '').replace(' ', '')
        if search_term == normalized_col or search_term in normalized_col or normalized_col in search_term:
            return col
    
    return None

def create_plot(df, dfw, plan, describe_stats, selected_columns=None):
    plot_spec = plan.get("plot")
    if not plot_spec:
        return None
    ptype = plot_spec.get("type", "bar")
    title = plot_spec.get("title", "Chart")
    plot_df = df if describe_stats else dfw
    
    # Use fuzzy matching to find columns
    x = find_column(plot_df, plot_spec.get("x"))
    y = find_column(plot_df, plot_spec.get("y"))
    
    # Fallback: auto-select columns if not found
    if not x and len(plot_df.columns) > 0:
        categorical_cols = plot_df.select_dtypes(include=['object', 'category']).columns
        x = categorical_cols[0] if len(categorical_cols) > 0 else plot_df.columns[0]
    if not y:
        numeric_cols = plot_df.select_dtypes(include=[np.number]).columns
        y = numeric_cols[0] if len(numeric_cols) > 0 else None
    
    try:
        if ptype == "pie" and x and x in plot_df.columns:
            value_counts = plot_df[x].value_counts().head(10)  # Limit to top 10 for readability
            fig = go.Figure(data=[go.Pie(labels=value_counts.index, values=value_counts.values, hole=0.3)])
            fig.update_layout(title=title, width=900, height=500)
            return fig
        elif ptype == "bar" and x and x in plot_df.columns and y and y in plot_df.columns:
            fig = px.bar(plot_df.head(50), x=x, y=y, title=title)  # Limit rows for performance
            fig.update_layout(width=900, height=500)
            return fig
        elif ptype == "line" and x and x in plot_df.columns and y and y in plot_df.columns:
            fig = px.line(plot_df.head(100), x=x, y=y, title=title, markers=True)
            fig.update_layout(width=900, height=500)
            return fig
        elif ptype == "hist" and y and y in plot_df.columns:
            fig = px.histogram(plot_df, x=y, title=title, nbins=30)
            fig.update_layout(width=900, height=500)
            return fig
        elif ptype == "scatter" and x and x in plot_df.columns and y and y in plot_df.columns:
            fig = px.scatter(plot_df.head(200), x=x, y=y, title=title)  # Limit for performance
            fig.update_layout(width=900, height=500)
            return fig
    except Exception as e:
        print(f"Error creating plot: {str(e)}")
        pass
    return None

def generate_insights(df, dfw, plan, llm):
    try:
        context_parts = []
        for op in plan.get("operations", []):
            if op.get("op") == "describe":
                cols = op.get("columns", [])
                for col in cols:
                    if col in df.columns:
                        desc = df[col].describe()
                        context_parts.append(f"\n{col} Statistics:\n{desc.to_string()}")
            elif op.get("op") == "groupby":
                context_parts.append(f"\nGrouped Results:\n{dfw.head(10).to_string()}")

        insights_prompt = get_insights_prompt(context_parts, plan.get('narrative', ''))

        response = llm.invoke([
            {"role": "system", "content": INSIGHTS_SYSTEM_PROMPT},
            {"role": "user", "content": insights_prompt}
        ])

        return response.content if hasattr(response, 'content') else str(response)
    except Exception as e:
        return f"Error generating insights: {str(e)}"

def analyze_question(question, selected_columns, uploaded_df, llm):
    if llm is None:
        return "API not initialized. Please restart.", None, None

    if uploaded_df is None:
        return "Please upload a dataset first.", None, None

    if not question.strip():
        return "Please enter a question.", None, None

    try:
        df_to_analyze = uploaded_df[selected_columns] if selected_columns else uploaded_df
        
        sample_data = df_to_analyze.head(3).to_string(max_cols=10, max_colwidth=20)
        
        if selected_columns:
            column_context = f"Selected columns for analysis: {', '.join(selected_columns)}\n"
        else:
            column_context = ""
        
        # data_ctx = f"""{column_context}Dataset: {len(df_to_analyze)} rows, {len(df_to_analyze.columns)} columns
# Columns: {', '.join(df_to_analyze.columns)}
# Sample data:
# {sample_data}"""

        enhanced_prompt = get_chart_prompt(question, df_to_analyze.columns.tolist(), sample_data)
        
        messages = [
            {"role": "system", "content": ENHANCED_SYSTEM_PROMPT},
            {"role": "user", "content": enhanced_prompt}
        ]

        response = llm.invoke(messages)
        raw_text = response.content if hasattr(response, 'content') else str(response)

        plan = parse_plan(raw_text)
        
        # CRITICAL VALIDATION: Remove plot if not explicitly requested
        plan = validate_ai_response(question, plan)

        if plan.get("type") == "explain":
            return plan.get("narrative", "No explanation provided"), None, None

        if plan.get("type") == "error":
            return plan.get("narrative", "Error occurred"), None, None

        if plan.get("plot"):
            plan["plot"] = validate_plot_spec(plan["plot"], df_to_analyze.columns.tolist())

        dfw, describe_stats = execute_plan(df_to_analyze, plan)

        # Only use narrative for explain type, avoid hallucinations for data operations
        has_data_operations = any(col.startswith(("count_", "values_")) for col in describe_stats.keys()) if describe_stats else False
        has_filtered_data = len(dfw) != len(df_to_analyze)
        
        if has_data_operations:
            response_text = "Analysis completed."
        elif has_filtered_data:
            response_text = f"Filter applied. Found {len(dfw)} matching rows out of {len(df_to_analyze)} total rows."
        else:
            response_text = plan.get("narrative", "Analysis complete")

        if describe_stats:
            response_text += "\n\nResults:\n"
            for col, stats in describe_stats.items():
                if col.startswith("count_"):
                    # Extract column and value from key for dynamic display
                    parts = col.replace('count_', '').split('_', 1)
                    if len(parts) == 2:
                        column_name, value_name = parts
                        response_text += f"\nCount of '{value_name}' in {column_name}: {int(stats)}\n"
                    else:
                        response_text += f"\n{col}: {int(stats) if isinstance(stats, (int, float, np.integer)) else stats}\n"
                elif col.startswith("values_"):
                    # Show all values in the column
                    column_name = col.replace('values_', '')
                    if hasattr(stats, 'to_string'):
                        response_text += f"\nAll values in {column_name}:\n{stats.to_string()}\n"
                    else:
                        response_text += f"\nAll values in {column_name}: {stats}\n"
                else:
                    if hasattr(stats, 'to_string'):
                        response_text += f"\n{col}:\n{stats.to_string()}\n"
                    else:
                        response_text += f"\n{col}: {stats}\n"

        # ONLY create visualization if explicitly specified in the plan
        fig = None
        if plan.get("plot"):
            fig = create_plot(df_to_analyze, dfw, plan, describe_stats, selected_columns)
        
        # FINAL VALIDATION: Block visualization if not explicitly requested
        fig = final_plot_validation(question, fig)
        
        if fig:
            response_text += "\n\nChart generated successfully!"
            if selected_columns and len(selected_columns) >= 1:
                response_text += f"\nUsing selected columns: {', '.join(selected_columns)}"

        if plan.get("insights_needed") and fig:
            insights = generate_insights(df_to_analyze, dfw, plan, llm)
            response_text += f"\n\nKey Insights:\n{insights}"

        result_table = None
        if len(dfw) != len(df_to_analyze):
            result_table = dfw.head(50)
        elif not describe_stats and len(dfw) > 0:
            result_table = dfw.head(50)

        return response_text, fig, result_table

    except Exception as e:
        return f"Error during analysis: {str(e)}", None, None
/**
 * Node capability catalog — the formData contract shared with the backend.
 *
 * One entry per canvas node type:
 * - id: stable snake_case identifier (matches the aliases already used by
 *   NodeInfoDialog PANEL_ALIASES / nodeDocs DOC_NAME_ALIASES). Use this to
 *   reference a node type in code — never the display name, which can change.
 * - name: display name, matches backend `node.name` (see NodeInfoDialog
 *   componentMap / nodeConnectionRules.json, the same identifiers used there)
 * - version: schema version for this node's argument contract.
 * - category: matches NodeCategory.name in the node library (Data,
 *   Visualization, Machine Learning, Miscellaneous).
 * - inputs / outputs: port shape, mirrors src/utils/nodeConnectionRules.json
 *   (a bare string is a single unnamed port of that data type; an array of
 *   {name, accepts|produces, required} objects is used when a node has more
 *   than one named port)
 * - arguments: a standard JSON Schema object describing this node's formData
 *   fields — `{ type: 'object', properties: {...}, required: [...] }` — the
 *   same shape Gemini (or any LLM) expects for structured output / function
 *   calling. Each property has a `type` ('string' | 'number' | 'integer' |
 *   'boolean' | 'array' | 'object'), `items` (element schema, for arrays),
 *   `properties` (sub-field schemas, for objects), `enum` (the fixed set of
 *   valid values, when the field is a choice), and a `default` matching what
 *   is actually sent when the field is left alone. Fields that must always
 *   be supplied are listed in the node's top-level `required` array instead
 *   of being flagged individually. Defaults and enums are read from each
 *   node's actual component code (not just its prose docs), since the two
 *   occasionally drift.
 *
 * If this catalog is ever handed to an LLM to generate a workflow graph, the
 * expected per-node output is `{ node_html_id: <id>, arguments: {...} }`
 * where `arguments` is a plain object of real values validated against the
 * matching entry's `arguments` schema here — not another schema.
 *
 * Order matches the live node library exactly: each node's `category` +
 * `order` columns in the node_editor.Node table (verified against the
 * running database), grouped by category in NodeCategory.id order
 * (Data → Visualization → Machine Learning → Miscellaneous) and sorted by
 * `order` within each category, same as NodeEditorLibrary.vue renders them.
 *
 * Default/initial UI state for each node's panel is NOT here — it lives with
 * the node itself (inline in the component, or in its utils/*Pipeline.js
 * file), since it's an implementation detail of that node's UI, not part of
 * the shared contract. Nodes that need a stable identifier import their own
 * id constant from below — nothing else should be imported from this file.
 */

export const NODE_SCHEMAS = [
  // --- Data ---------------------------------------------------------------

  {
    id: 'read_json',
    name: 'Read JSON',
    version: 1,
    category: 'Data',
    inputs: [],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        file_id: {
          type: 'integer',
          description: 'Document ID of the JSON file to read.',
        },
      },
      required: ['file_id'],
    },
  },

  {
    id: 'read_csv',
    name: 'Read CSV',
    version: 1,
    category: 'Data',
    inputs: [],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        file_id: {
          type: 'integer',
          description: 'Document ID of the CSV file to read.',
        },
      },
      required: ['file_id'],
    },
  },

  {
    id: 'read_excel',
    name: 'Read Excel',
    version: 1,
    category: 'Data',
    inputs: [],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        file_id: {
          type: 'integer',
          description: 'Document ID of the Excel workbook to read.',
        },
        sheet_name: {
          type: 'string',
          default: null,
          description: 'Worksheet to read; falls back to the first sheet if omitted or not found.',
        },
      },
      required: ['file_id'],
    },
  },

  {
    id: 'get_api',
    name: 'Get API',
    version: 1,
    category: 'Data',
    inputs: [],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        url: {
          type: 'string',
          description: 'The endpoint to call.',
        },
        auth: {
          type: 'object',
          properties: {
            type: {
              type: 'string', enum: ['none', 'bearer', 'basic', 'apikey', 'oauth'], default: 'none',
            },
            bearerToken: { type: 'string', default: '' },
            username: { type: 'string', default: '' },
            password: { type: 'string', default: '' },
            apiKey: {
              type: 'object',
              properties: {
                key: { type: 'string', default: '' },
                value: { type: 'string', default: '' },
                location: { type: 'string', enum: ['header', 'query'], default: 'header' },
              },
            },
            oauthToken: { type: 'string', default: '' },
          },
          default: { type: 'none' },
          description: 'How to authenticate the request.',
        },
        headers: {
          type: 'array',
          items: {
            type: 'object',
            properties: { key: { type: 'string' }, value: { type: 'string' } },
          },
          default: [],
          description: 'Optional HTTP headers to send with the request.',
        },
        queryParams: {
          type: 'array',
          items: {
            type: 'object',
            properties: { key: { type: 'string' }, value: { type: 'string' } },
          },
          default: [],
          description: 'Optional URL query parameters.',
        },
      },
      required: ['url'],
    },
  },

  {
    id: 'inspect',
    name: 'Inspect',
    version: 1,
    category: 'Data',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {},
      required: [],
    },
  },

  {
    id: 'flatten',
    name: 'Flatten',
    version: 1,
    category: 'Data',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        nested_columns: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Which nested list columns to explode into their own rows.',
        },
      },
      required: [],
    },
  },

  {
    id: 'merge',
    name: 'Merge',
    version: 1,
    category: 'Data',
    inputs: [
      { name: 'left', accepts: 'table', required: true },
      { name: 'right', accepts: 'table', required: true },
    ],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        how: {
          type: 'string',
          enum: ['inner', 'left', 'right', 'outer'],
          default: 'inner',
          description: 'How to match rows between the two tables.',
        },
        join_keys: {
          type: 'object',
          properties: {
            left: { type: 'array', items: { type: 'string' } },
            right: { type: 'array', items: { type: 'string' } },
          },
          description: 'Paired key columns from the left and right table.',
        },
        conflict_resolution: {
          type: 'string',
          enum: ['suffix', 'drop_right', 'drop_left', 'manual'],
          default: 'suffix',
          description: 'How to handle columns that exist in both tables with the same name.',
        },
        suffixes: {
          type: 'array',
          items: { type: 'string' },
          default: ['_x', '_y'],
          description: 'Text appended to conflicting column names when conflict_resolution is suffix.',
        },
        keep_all_columns: {
          type: 'boolean',
          default: true,
          description: 'When false, only the columns in output_columns are kept.',
        },
        output_columns: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Which columns to keep. Only used when keep_all_columns is false.',
        },
        allow_many_to_many: {
          type: 'boolean',
          default: false,
          description: 'Safety check — enable only if duplicate keys are expected on both sides.',
        },
        manual_renames: {
          type: 'object',
          default: {},
          description: 'Custom {columnName: newName} renames. Only used when conflict_resolution is manual.',
        },
      },
      required: ['join_keys'],
    },
  },

  {
    id: 'cleaning',
    name: 'Cleaning',
    version: 1,
    category: 'Data',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        cleaning_pipeline: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              step: {
                type: 'string',
                enum: [
                  'duplicates', 'missing_values', 'text_clean', 'column_names', 'outliers',
                  'value_mapping', 'validation',
                ],
              },
              enabled: { type: 'boolean', default: false },
              config: {
                type: 'object',
                description: 'Step-specific settings — shape depends on step (see stepOptions '
                  + 'and the step reference below).',
              },
            },
          },
          default: [
            { step: 'duplicates', enabled: false, config: { mode: 'all', subset_columns: [] } },
            {
              step: 'missing_values',
              enabled: false,
              config: {
                strategy: 'fill_mean',
                drop_columns_max_null_fraction: 0.5,
                fill_constant_value: '0',
              },
            },
            {
              step: 'text_clean',
              enabled: false,
              config: {
                trim_whitespace: false,
                case_normalization: 'none',
                remove_special_characters: false,
                standardize_spacing: false,
                columns: [],
              },
            },
            { step: 'column_names', enabled: false, config: { style: 'snake_case' } },
            {
              step: 'outliers',
              enabled: false,
              config: {
                mode: 'remove_iqr', columns: [], iqr_multiplier: 1.5, z_threshold: 3,
              },
            },
            { step: 'value_mapping', enabled: false, config: { mappings: [] } },
            { step: 'validation', enabled: false, config: { invalid_action: 'drop', rules: [] } },
          ],
          description: 'Ordered cleaning steps: duplicates, missing_values, text_clean, '
            + 'column_names, outliers, value_mapping, validation — each independently enabled.',
          stepOptions: {
            duplicates: { mode: ['all', 'subset'] },
            missing_values: {
              strategy: [
                'drop_rows', 'drop_columns', 'fill_mean', 'fill_median', 'fill_mode',
                'fill_constant', 'ffill', 'bfill',
              ],
            },
            text_clean: { case_normalization: ['none', 'lower', 'upper'] },
            column_names: { style: ['snake_case', 'lower_underscore'] },
            outliers: { mode: ['remove_iqr', 'winsorize_iqr', 'z_flag'] },
            validation: {
              invalid_action: ['drop', 'flag', 'error_output'],
              rule_type: ['between', 'contains', 'gt', 'gte'],
            },
          },
        },
      },
      required: [],
    },
  },

  {
    id: 'schema_editor',
    name: 'Schema Editor',
    version: 1,
    category: 'Data',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        schema_pipeline: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              step: {
                type: 'string',
                enum: [
                  'rename', 'drop', 'duplicate', 'dtypes', 'reorder', 'sort', 'rank', 'calculate',
                ],
              },
              enabled: { type: 'boolean', default: false },
              strict: { type: 'boolean', default: true },
              config: {
                type: 'object',
                description: 'Step-specific settings — shape depends on step (see stepOptions '
                  + 'and the step reference below).',
              },
            },
          },
          default: [
            {
              step: 'rename', enabled: false, strict: true, config: { renames: [] },
            },
            {
              step: 'drop', enabled: false, strict: true, config: { columns: [] },
            },
            {
              step: 'duplicate', enabled: false, strict: true, config: { duplicates: [] },
            },
            {
              step: 'dtypes', enabled: false, strict: true, config: { overrides: [] },
            },
            {
              step: 'reorder', enabled: false, strict: true, config: { column_order: [] },
            },
            {
              step: 'sort',
              enabled: false,
              strict: true,
              stable_sort: true,
              config: { sort_keys: [], limit_rows: null },
            },
            {
              step: 'rank', enabled: false, strict: true, stable_sort: true, config: { ranks: [] },
            },
            {
              step: 'calculate', enabled: false, strict: true, config: { expressions: [] },
            },
          ],
          description: 'Ordered column operations: rename, drop, duplicate, dtypes, reorder, sort, '
            + 'rank, calculate. Always runs in that fixed order regardless of panel arrangement.',
          stepOptions: {
            dtypes: {
              target_type: [
                'string', 'int', 'float', 'bool', 'datetime', 'date', 'categorical', 'json', 'list',
              ],
            },
            rank: { method: ['dense', 'min', 'max', 'average', 'first'] },
            sort: { ascending: [true, false] },
          },
        },
      },
      required: [],
    },
  },

  {
    id: 'filter',
    name: 'Filter',
    version: 1,
    category: 'Data',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        filter_pipeline: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              column: { type: 'string' },
              operator: {
                type: 'string',
                enum: ['eq', 'ne', 'gte', 'lte', 'contains', 'starts_with', 'ends_with'],
                default: 'eq',
              },
              value: { type: 'string', default: '' },
            },
          },
          default: [],
          description: 'Ordered {column, operator, value} conditions combined with AND.',
        },
      },
      required: [],
    },
  },

  {
    id: 'aggregation',
    name: 'Aggregation',
    version: 1,
    category: 'Data',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        pivot_mode: {
          type: 'boolean',
          default: false,
          description: 'Toggles between a group-by summary and a pivot table.',
        },
        group_by: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Columns that define each group. Used in group-by mode.',
        },
        aggregation_rules: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              column: { type: 'string' },
              operation: {
                type: 'string',
                enum: [
                  'sum', 'mean', 'median', 'min', 'max', 'count', 'nunique', 'std', 'var',
                  'first', 'last',
                ],
                default: 'sum',
              },
              output_column: { type: 'string', default: '' },
            },
          },
          description: 'What to compute per group: {column, operation, output_column}.',
        },
        pivot_rows: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: "Columns placed on the pivot table's rows. Pivot mode only.",
        },
        pivot_columns: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: "Columns spread across the pivot table's columns. Pivot mode only.",
        },
        pivot_values: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Numeric columns summarized inside the pivot table. Pivot mode only.',
        },
        pivot_aggfunc: {
          type: 'string',
          enum: [
            'sum', 'mean', 'median', 'min', 'max', 'count', 'nunique', 'std', 'var',
            'first', 'last',
          ],
          default: null,
          description: 'How pivot values are summarized. Pivot mode only.',
        },
        post_aggregation_filter: {
          type: 'string',
          default: '',
          description: 'Optional expression to filter the summarized result.',
        },
        sort_column: {
          type: 'string',
          default: null,
          description: 'Column to sort the result by.',
        },
        sort_descending: {
          type: 'boolean',
          default: false,
          description: 'Sorts largest-to-smallest when enabled.',
        },
        limit_rows: {
          type: 'integer',
          default: null,
          description: 'Keep only the top N rows after sorting.',
        },
        custom_expressions: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              output_column: { type: 'string', default: '' },
              expression: { type: 'string', default: '' },
            },
          },
          default: [],
          description: 'Extra {output_column, expression} columns computed after summarizing.',
        },
        time_bucket_column: {
          type: 'string',
          default: null,
          description: 'A date/time column to bucket by day, week, or month before summarizing.',
        },
        time_bucket: {
          type: 'string',
          enum: ['day', 'week', 'month'],
          default: null,
          description: 'Bucket size. Only sent when time_bucket_column is set.',
        },
      },
      required: ['aggregation_rules'],
    },
  },

  {
    id: 'save_file',
    name: 'Save File',
    version: 1,
    category: 'Data',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        format: {
          type: 'string',
          enum: ['csv', 'json', 'excel'],
          description: 'The file type to export.',
        },
        file_name: {
          type: 'string',
          default: null,
          description: 'Name for the exported file, without an extension.',
        },
      },
      required: ['format'],
    },
  },

  // --- Visualization -------------------------------------------------------

  {
    id: 'bar_chart',
    name: 'Bar Chart',
    version: 1,
    category: 'Visualization',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        x_column: {
          type: 'string',
          description: 'Usually a category column.',
        },
        y_column: {
          type: 'string',
          description: 'Usually a numeric column.',
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the chart.',
        },
      },
      required: ['x_column', 'y_column'],
    },
  },

  {
    id: 'line_chart',
    name: 'Line Chart',
    version: 1,
    category: 'Visualization',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        x_column: {
          type: 'string',
          description: 'Often a date or sequence column.',
        },
        y_column: {
          type: 'string',
          description: 'Numeric series to plot.',
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the chart.',
        },
        mode: {
          type: 'string',
          enum: ['lines', 'markers', 'lines+markers'],
          default: 'lines',
          description: 'Whether points are connected with lines, shown as markers, or both.',
        },
        line_shape: {
          type: 'string',
          enum: ['linear', 'spline', 'vhv', 'hvh', 'vh', 'hv'],
          default: 'linear',
          description: 'The curve style used to connect points.',
        },
        line_dash: {
          type: 'string',
          enum: ['solid', 'dash', 'dot', 'dashdot'],
          default: 'solid',
          description: "The line's dash pattern.",
        },
        connect_gaps: {
          type: 'boolean',
          default: false,
          description: 'When on, missing values are bridged instead of leaving a break in the line.',
        },
      },
      required: ['x_column', 'y_column'],
    },
  },

  {
    id: 'scatter_plot',
    name: 'Scatter Plot',
    version: 1,
    category: 'Visualization',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        x_column: {
          type: 'string',
          description: 'First numeric column.',
        },
        y_column: {
          type: 'string',
          description: 'Second numeric column.',
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the chart.',
        },
        mode: {
          type: 'string',
          enum: ['markers', 'lines', 'lines+markers', 'markers+text'],
          default: 'markers',
          description: 'How points are drawn.',
        },
        marker_size: {
          type: 'number',
          default: 12,
          description: 'Size of each point (1-64).',
        },
        color_column: {
          type: 'string',
          default: null,
          description: 'Optional column used to color points.',
        },
        text_column: {
          type: 'string',
          default: null,
          description: 'Optional text shown next to each point. Only used with mode markers+text.',
        },
        text_position: {
          type: 'string',
          enum: [
            'top center', 'bottom center', 'middle center', 'top left', 'top right',
            'bottom left', 'bottom right',
          ],
          default: 'top center',
          description: 'Where point labels are placed. Only used with mode markers+text.',
        },
        group_column: {
          type: 'string',
          default: null,
          description: 'Optional column used to split points into separate series.',
        },
        scatter_gap: {
          type: 'number',
          default: null,
          description: 'Spacing (0-2) between grouped series. Only used when group_column is set.',
        },
      },
      required: ['x_column', 'y_column'],
    },
  },

  {
    id: 'pie_chart',
    name: 'Pie Chart',
    version: 1,
    category: 'Visualization',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        labels_column: {
          type: 'string',
          description: 'Category names.',
        },
        values_column: {
          type: 'string',
          description: 'Numeric sizes for each slice.',
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the chart.',
        },
        hole: {
          type: 'number',
          default: 0,
          description: 'Size of the center hole (0-0.95) — above 0 turns the pie into a donut chart.',
        },
        textinfo: {
          type: 'string',
          enum: [
            'none', 'label', 'percent', 'label+percent', 'value', 'label+value', 'value+percent',
            'label+value+percent',
          ],
          default: 'label+percent',
          description: 'What text is shown on each slice.',
        },
        textposition: {
          type: 'string',
          enum: ['auto', 'inside', 'outside', 'none'],
          default: 'auto',
          description: 'Where slice labels are placed.',
        },
        insidetextorientation: {
          type: 'string',
          enum: ['auto', 'horizontal', 'radial', 'tangential'],
          default: 'auto',
          description: 'Orientation of labels placed inside slices.',
        },
        hoverinfo: {
          type: 'string',
          enum: ['label+percent', 'label+percent+name', 'label+value', 'all', 'none', 'skip'],
          default: 'label+percent',
          description: 'What appears in the tooltip on hover.',
        },
        automargin: {
          type: 'boolean',
          default: true,
          description: 'Automatically adjusts spacing so labels are not cut off.',
        },
      },
      required: ['labels_column', 'values_column'],
    },
  },

  {
    id: 'heatmap',
    name: 'Heatmap',
    version: 1,
    category: 'Visualization',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        x_column: {
          type: 'string',
          description: 'First dimension.',
        },
        y_column: {
          type: 'string',
          description: 'Second dimension.',
        },
        z_column: {
          type: 'string',
          description: 'Numeric intensity value.',
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the chart.',
        },
        colorscale: {
          type: 'string',
          enum: [
            'Viridis', 'Cividis', 'Plasma', 'Inferno', 'Magma', 'Hot', 'YlOrRd', 'YlGnBu',
            'Blues', 'Greens', 'Greys', 'Portland', 'Blackbody', 'Electric', 'Picnic', 'Rainbow',
          ],
          default: 'Hot',
          description: 'The color gradient used to represent intensity.',
        },
        showscale: {
          type: 'boolean',
          default: true,
          description: 'Displays the color scale legend beside the chart.',
        },
        reversescale: {
          type: 'boolean',
          default: false,
          description: 'Flips the direction of the color gradient.',
        },
        hoverongaps: {
          type: 'boolean',
          default: false,
          description: 'Whether hovering shows a tooltip over cells with no value.',
        },
      },
      required: ['x_column', 'y_column', 'z_column'],
    },
  },

  {
    id: 'time_series',
    name: 'Time Series',
    version: 1,
    category: 'Visualization',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        x_column: {
          type: 'string',
          description: 'Date or datetime column.',
        },
        y_columns: {
          type: 'array',
          items: { type: 'string' },
          description: 'One or more numeric metrics (up to 12 columns).',
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the chart.',
        },
        mode: {
          type: 'string',
          enum: ['lines', 'markers', 'lines+markers'],
          default: 'lines',
          description: 'Whether points are connected with lines, shown as markers, or both.',
        },
        rangeslider: {
          type: 'boolean',
          default: false,
          description: 'Adds a slider below the chart for zooming into a time range.',
        },
        rangeselector: {
          type: 'boolean',
          default: false,
          description: 'Adds quick-select range buttons above the chart.',
        },
        connect_gaps: {
          type: 'boolean',
          default: false,
          description: 'When on, missing values are bridged instead of leaving a break in the line.',
        },
        x_range_start: {
          type: 'string',
          default: null,
          description: 'Optional ISO date to limit the initial view start.',
        },
        x_range_end: {
          type: 'string',
          default: null,
          description: 'Optional ISO date to limit the initial view end.',
        },
      },
      required: ['x_column', 'y_columns'],
    },
  },

  {
    id: 'box_plot',
    name: 'Box Plot',
    version: 1,
    category: 'Visualization',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        y_columns: {
          type: 'array',
          items: { type: 'string' },
          description: 'Numeric column(s) to plot (up to 12).',
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the chart.',
        },
        orientation: {
          type: 'string',
          enum: ['v', 'h'],
          default: 'v',
          description: 'Whether boxes are drawn vertically (v) or horizontally (h).',
        },
        boxpoints: {
          type: 'string',
          enum: ['false', 'all', 'outliers', 'suspectedoutliers'],
          default: 'false',
          description: 'Which individual data points are drawn alongside the box.',
        },
        boxmean: {
          type: 'string',
          enum: ['false', 'true', 'sd'],
          default: 'false',
          description: 'Adds a mean line, optionally with a standard-deviation band.',
        },
        jitter: {
          type: 'number',
          default: 0.3,
          description: "Horizontal scatter (0-1) applied to displayed points so they don't overlap.",
        },
        pointpos: {
          type: 'number',
          default: -1.8,
          description: 'How far displayed points are offset from the box.',
        },
        category_column: {
          type: 'string',
          default: null,
          description: 'Optional grouping column.',
        },
        group_column: {
          type: 'string',
          default: null,
          description: 'Optional column used to split each category into side-by-side boxes.',
        },
        boxmode: {
          type: 'string',
          enum: ['group', 'overlay'],
          default: 'group',
          description: 'When grouping is used, whether boxes sit side-by-side or overlap.',
        },
      },
      required: ['y_columns'],
    },
  },

  {
    id: 'treemap',
    name: 'Treemap',
    version: 1,
    category: 'Visualization',
    inputs: ['table'],
    outputs: [],
    arguments: {
      type: 'object',
      properties: {
        labels_column: {
          type: 'string',
          description: 'Category labels.',
        },
        parents_column: {
          type: 'string',
          description: 'Parent category for the hierarchy.',
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the chart.',
        },
        values_column: {
          type: 'string',
          default: null,
          description: 'Numeric size of each block. Defaults to equal-sized blocks.',
        },
        textinfo: {
          type: 'string',
          enum: [
            'label', 'label+value', 'label+percent parent', 'label+percent entry',
            'label+value+percent parent+percent entry', 'current path', 'none',
          ],
          default: 'label+value',
          description: 'What text is shown on each block.',
        },
        branchvalues: {
          type: 'string',
          enum: ['remainder', 'total'],
          default: 'remainder',
          description: "Whether a parent's value must equal the sum of its children (total) or "
            + 'can include its own remainder.',
        },
        pathbar: {
          type: 'boolean',
          default: true,
          description: 'Shows a breadcrumb bar for navigating the hierarchy.',
        },
        ids_column: {
          type: 'string',
          default: null,
          description: 'Optional unique ID column, useful when labels repeat across branches.',
        },
        colorscale: {
          type: 'string',
          enum: [
            'Viridis', 'Cividis', 'Plasma', 'Inferno', 'Magma', 'Hot', 'YlOrRd', 'YlGnBu',
            'Blues', 'Greens', 'Greys', 'Portland', 'Blackbody', 'Electric', 'Picnic', 'Rainbow',
          ],
          default: null,
          description: 'Optional color gradient, using the same options as Heatmap.',
        },
        maxdepth: {
          type: 'integer',
          default: null,
          description: 'Limits how many hierarchy levels are shown at once.',
        },
      },
      required: ['labels_column', 'parents_column'],
    },
  },

  // --- Machine Learning ----------------------------------------------------

  {
    id: 'split_data',
    name: 'Split Data',
    version: 1,
    category: 'Machine Learning',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        test_size: {
          type: 'number',
          default: 0.25,
          description: 'Share of rows reserved for testing (fraction, percent, or row count).',
        },
        train_size: {
          type: 'number',
          default: null,
          description: 'Optional explicit training share, instead of using the remainder.',
        },
        random_state: {
          type: 'integer',
          default: 42,
          description: 'Fixes the randomness so the same split can be reproduced.',
        },
        shuffle: {
          type: 'boolean',
          default: true,
          description: 'Whether rows are shuffled before splitting.',
        },
        stratify_mode: {
          type: 'string',
          enum: ['auto', 'none', 'column'],
          default: 'auto',
          description: 'Keeps class balance between train/test sets — automatically, off, or by column.',
        },
        task_type: {
          type: 'string',
          enum: ['auto', 'classification', 'regression'],
          default: 'auto',
          description: 'Helps decide how balancing works.',
        },
        stratify_column: {
          type: 'string',
          default: null,
          description: 'Column used to keep class balance. Only used when stratify_mode is column.',
        },
      },
      required: [],
    },
  },

  {
    id: 'feature_select',
    name: 'Feature Select',
    version: 1,
    category: 'Machine Learning',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        target_column: {
          type: 'string',
          description: 'The column you want to predict.',
        },
        task_type: {
          type: 'string',
          enum: ['auto', 'classification', 'regression'],
          default: 'auto',
          description: 'What kind of prediction this is.',
        },
        id_column: {
          type: 'string',
          default: null,
          description: 'Optional identifier column carried through unchanged (not used as a feature).',
        },
        exclude_columns: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Columns to leave out of the feature set entirely.',
        },
        feature_columns: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Input columns for the model. Defaults to all columns except target, ID, '
            + 'and excluded columns.',
        },
      },
      required: ['target_column'],
    },
  },

  {
    id: 'preprocess',
    name: 'Preprocess',
    version: 1,
    category: 'Machine Learning',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        numeric_scaler: {
          type: 'string',
          enum: ['none', 'standard', 'robust', 'minmax'],
          default: 'none',
          description: 'Optional scaling applied to numeric columns.',
        },
        categorical_encoder: {
          type: 'string',
          enum: ['none', 'onehot', 'ordinal', 'label'],
          default: 'none',
          description: 'How categories become model-ready values, by default.',
        },
        categorical_encoders: {
          type: 'object',
          default: {},
          description: 'Per-column overrides of the default encoding: {columnName: encoding}, '
            + 'where encoding is one of none, onehot, ordinal, label.',
        },
        encode_target: {
          type: 'boolean',
          default: true,
          description: 'Whether the target column is also encoded (for classification labels).',
        },
        drop_constant: {
          type: 'boolean',
          default: false,
          description: 'Removes columns that barely vary across rows.',
        },
        variance_threshold: {
          type: 'number',
          default: 0,
          description: 'How little variation counts as "constant". Only used when drop_constant is on.',
        },
        selection_method: {
          type: 'string',
          enum: ['none', 'select_k_best', 'select_percentile'],
          default: 'none',
          description: 'Optional statistical filtering to automatically keep only the strongest features.',
        },
        k: {
          type: 'integer',
          default: 10,
          description: 'How many top features to keep. Only used when selection_method is select_k_best.',
        },
        percentile: {
          type: 'number',
          default: 25,
          description: 'Percent (0-100) of top features to keep. Only used when selection_method '
            + 'is select_percentile.',
        },
        score_func: {
          type: 'string',
          enum: ['f_classif', 'mutual_info_classif', 'f_regression', 'mutual_info_regression'],
          default: null,
          description: 'The statistical test used to rank features.',
        },
        random_state: {
          type: 'integer',
          default: 42,
          description: 'Fixes randomness for the mutual-info scoring functions.',
        },
      },
      required: [],
    },
  },

  {
    id: 'train',
    name: 'Train',
    version: 1,
    category: 'Machine Learning',
    inputs: ['table'],
    outputs: ['model'],
    arguments: {
      type: 'object',
      properties: {
        task_type: {
          type: 'string',
          enum: ['classification', 'regression'],
          description: 'What kind of model to train.',
        },
        target_column: {
          type: 'string',
          default: null,
          description: 'The column being predicted, if not already set upstream by Feature Select.',
        },
        random_state: {
          type: 'integer',
          default: 42,
          description: 'Fixes randomness so training can be reproduced.',
        },
        use_early_stopping: {
          type: 'boolean',
          default: false,
          description: 'Stops training early once the model stops improving.',
        },
        early_stopping_rounds: {
          type: 'integer',
          default: null,
          description: 'How many rounds without improvement before stopping. Only used when '
            + 'use_early_stopping is on.',
        },
        class_weight: {
          type: 'string',
          default: null,
          description: 'Optional freeform setting (e.g. "balanced") to compensate for imbalanced '
            + 'classes. Only used for classification.',
        },
        n_estimators: {
          type: 'integer',
          default: 100,
          description: 'How many boosting rounds/trees the model builds.',
        },
        learning_rate: {
          type: 'number',
          default: 0.1,
          description: 'How much each tree corrects the previous ones.',
        },
        max_depth: {
          type: 'integer',
          default: -1,
          description: 'Maximum depth of each tree (-1 means no limit).',
        },
        num_leaves: {
          type: 'integer',
          default: 31,
          description: 'Maximum leaves per tree — controls model complexity.',
        },
        min_child_samples: {
          type: 'integer',
          default: 20,
          description: 'Minimum data points required in a leaf.',
        },
        subsample: {
          type: 'number',
          default: 1.0,
          description: 'Fraction (0-1) of rows randomly used per boosting round.',
        },
        colsample_bytree: {
          type: 'number',
          default: 1.0,
          description: 'Fraction (0-1) of columns randomly used per tree.',
        },
      },
      required: ['task_type'],
    },
  },

  {
    id: 'evaluation',
    name: 'Evaluation',
    version: 1,
    category: 'Machine Learning',
    inputs: ['model'],
    outputs: ['model', 'metrics'],
    arguments: {
      type: 'object',
      properties: {
        average: {
          type: 'string',
          enum: ['weighted', 'macro', 'micro'],
          default: 'weighted',
          description: 'How per-class metrics are combined into one score for multi-class classification.',
        },
        threshold_node_item_id: {
          type: 'integer',
          default: null,
          description: 'Optional link to a Threshold Tuner node for choosing the classification cutoff.',
        },
        classification_threshold: {
          type: 'number',
          default: 0.5,
          description: 'Cutoff (0-1) used to turn predicted probabilities into a class. '
            + 'Only used for classification.',
        },
      },
      required: [],
    },
  },

  {
    id: 'predict',
    name: 'Predict',
    version: 1,
    category: 'Machine Learning',
    inputs: [
      { name: 'model', accepts: 'model', required: true },
      { name: 'data', accepts: 'table', required: true },
    ],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        classification_threshold: {
          type: 'number',
          default: 0.5,
          description: 'Cutoff (0-1) used to turn predicted probabilities into a class. '
            + 'Only used for classification models.',
        },
      },
      required: [],
    },
  },

  {
    id: 'clustering',
    name: 'Clustering',
    version: 1,
    category: 'Machine Learning',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        algorithm: {
          type: 'string',
          enum: ['kmeans', 'dbscan', 'agglomerative', 'birch'],
          description: 'Which clustering method to use.',
        },
        scale_features: {
          type: 'boolean',
          default: true,
          description: 'Standardizes numeric columns before clustering so no single column dominates.',
        },
        cluster_label_column: {
          type: 'string',
          default: 'cluster',
          description: "Name of the new column added with each row's cluster assignment.",
        },
        theme: {
          type: 'string',
          enum: [
            'plotly_dark', 'plotly', 'plotly_white', 'simple_white', 'ggplot2', 'seaborn',
            'presentation', 'none',
          ],
          default: 'plotly_dark',
          description: 'Visual theme for the cluster chart.',
        },
        id_column: {
          type: 'string',
          default: null,
          description: 'Optional identifier column carried through unchanged (not used as a feature).',
        },
        exclude_columns: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Columns to leave out of clustering entirely.',
        },
        feature_columns: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Columns used for clustering. Defaults to all remaining numeric columns, '
            + 'or inherited from Preprocess.',
        },
        n_clusters: {
          type: 'integer',
          default: 3,
          description: 'Fixed number of clusters to find. Used by K-Means always; by Agglomerative '
            + 'unless Distance threshold is set; optional for BIRCH. Not used by DBSCAN.',
        },
        max_iter: {
          type: 'integer',
          default: 300,
          description: 'K-Means only — maximum refinement passes.',
        },
        random_state: {
          type: 'integer',
          default: 42,
          description: 'K-Means only — fixes randomness for reproducible results.',
        },
        kmeans_algorithm: {
          type: 'string',
          enum: ['lloyd', 'elkan'],
          default: 'lloyd',
          description: 'K-Means only — the underlying algorithm variant.',
        },
        eps: {
          type: 'number',
          default: 0.5,
          description: 'DBSCAN only — max distance between two points to be considered neighbors.',
        },
        min_samples: {
          type: 'integer',
          default: 5,
          description: 'DBSCAN only — minimum neighbors required to form a dense region.',
        },
        metric: {
          type: 'string',
          enum: ['euclidean', 'manhattan', 'cosine', 'minkowski'],
          default: 'euclidean',
          description: 'DBSCAN only — how distance between points is measured.',
        },
        linkage: {
          type: 'string',
          enum: ['ward', 'complete', 'average', 'single'],
          default: 'ward',
          description: 'Agglomerative only — how distance between clusters is measured when merging.',
        },
        distance_threshold: {
          type: 'number',
          default: null,
          description: 'Agglomerative only — merge clusters until they are this far apart, instead '
            + 'of choosing a fixed cluster count.',
        },
        threshold: {
          type: 'number',
          default: 0.5,
          description: 'BIRCH only — radius controlling how points are grouped into sub-clusters.',
        },
        branching_factor: {
          type: 'integer',
          default: 50,
          description: 'BIRCH only — maximum children per internal node in its clustering tree.',
        },
      },
      required: ['algorithm'],
    },
  },

  {
    id: 'feature_rank',
    name: 'Feature Rank',
    version: 1,
    category: 'Machine Learning',
    inputs: ['model'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        importance_type: {
          type: 'string',
          enum: ['gain', 'split', 'cover', 'auto'],
          default: 'gain',
          description: 'Which measure of feature importance to show.',
        },
        top_n: {
          type: 'integer',
          default: 25,
          description: 'How many top features to display.',
        },
        ignore_zero: {
          type: 'boolean',
          default: true,
          description: 'Hides features that had no measurable effect on the model.',
        },
        precision: {
          type: 'integer',
          default: 3,
          description: 'How many decimal places importance scores are rounded to.',
        },
      },
      required: [],
    },
  },

  // --- Miscellaneous ---------------------------------------------------------

  {
    id: 'python_code',
    name: 'Python Code',
    version: 1,
    category: 'Miscellaneous',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        code: {
          type: 'string',
          description: 'Python that reads the input table and writes the output table.',
        },
        llm_prompt: {
          type: 'string',
          default: null,
          description: 'The last prompt used to ask the AI assistant to draft this code.',
        },
      },
      required: ['code'],
    },
  },

  {
    id: 'rest_api',
    name: 'Rest API',
    version: 1,
    category: 'Miscellaneous',
    inputs: ['table'],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        method: {
          type: 'string',
          enum: ['POST', 'PUT', 'PATCH', 'DELETE'],
          description: 'The HTTP method used to send the upstream rows.',
        },
        url: {
          type: 'string',
          description: 'Where to send the request.',
        },
        auth: {
          type: 'object',
          properties: {
            type: {
              type: 'string', enum: ['none', 'bearer', 'basic', 'apikey', 'oauth'], default: 'none',
            },
            authUrl: { type: 'string', default: '' },
            tokenUrl: { type: 'string', default: '' },
            bearerToken: { type: 'string', default: '' },
            oauthToken: { type: 'string', default: '' },
            refreshToken: { type: 'string', default: '' },
            authVerified: { type: 'boolean', default: false },
            username: { type: 'string', default: '' },
            password: { type: 'string', default: '' },
            clientId: { type: 'string', default: '' },
            clientSecret: { type: 'string', default: '' },
            apiKey: {
              type: 'object',
              properties: {
                key: { type: 'string', default: '' },
                value: { type: 'string', default: '' },
                location: { type: 'string', enum: ['header', 'query'], default: 'header' },
              },
            },
          },
          default: { type: 'none' },
          description: 'How to authenticate the request.',
        },
        headers: {
          type: 'array',
          items: {
            type: 'object',
            properties: { key: { type: 'string' }, value: { type: 'string' } },
          },
          default: [],
          description: 'Optional headers such as auth tokens.',
        },
        queryParams: {
          type: 'array',
          items: {
            type: 'object',
            properties: { key: { type: 'string' }, value: { type: 'string' } },
          },
          default: [],
          description: 'Optional URL query parameters.',
        },
        upstream_body_format: {
          type: 'string',
          enum: ['object', 'array'],
          default: 'object',
          description: 'Whether upstream rows are sent as one object per request, or a JSON array.',
        },
      },
      required: ['method', 'url'],
    },
  },

  {
    id: 'condition_router',
    name: 'Condition Router',
    version: 1,
    category: 'Miscellaneous',
    inputs: ['table'],
    outputs: [
      { name: 'yes', produces: 'table' },
      { name: 'no', produces: 'table' },
    ],
    arguments: {
      type: 'object',
      properties: {
        column: {
          type: 'string',
          description: 'Which column to evaluate.',
        },
        aggregate: {
          type: 'string',
          enum: ['first', 'any', 'all', 'mean', 'min', 'max', 'sum'],
          default: 'first',
          description: 'How multiple rows are reduced to one value before comparing.',
        },
        operator: {
          type: 'string',
          enum: ['eq', 'ne', 'gt', 'gte', 'lt', 'lte', 'contains'],
          default: 'gte',
          description: 'How the column value is compared against the threshold.',
        },
        threshold: {
          type: 'string',
          description: 'The value used for the Yes/No decision.',
        },
        true_branch: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Downstream node IDs that run when the condition is true.',
        },
        false_branch: {
          type: 'array',
          items: { type: 'string' },
          default: [],
          description: 'Downstream node IDs that run when the condition is false.',
        },
      },
      required: ['column', 'threshold'],
    },
  },

  {
    id: 'fuzzy_join',
    name: 'Fuzzy Join',
    version: 1,
    category: 'Miscellaneous',
    inputs: [
      { name: 'primary', accepts: 'table', required: true },
      { name: 'lookup', accepts: 'table', required: true },
    ],
    outputs: ['table'],
    arguments: {
      type: 'object',
      properties: {
        match_keys: {
          type: 'object',
          properties: {
            left: { type: 'array', items: { type: 'string' } },
            right: { type: 'array', items: { type: 'string' } },
          },
          description: 'Text columns compared for a fuzzy match between the two tables.',
        },
        datasets: {
          type: 'object',
          properties: {
            primary: {
              type: 'object',
              properties: {
                name: { type: 'string', default: 'primary' },
                pre_cleaned: { type: 'boolean', default: false },
              },
            },
            lookup: {
              type: 'object',
              properties: {
                name: { type: 'string', default: 'lookup' },
                weight: { type: 'number', default: 1 },
                pre_cleaned: { type: 'boolean', default: false },
              },
            },
          },
          default: {
            primary: { name: 'primary', pre_cleaned: false },
            lookup: { name: 'lookup', weight: 1, pre_cleaned: false },
          },
          description: 'Optional labels and a lookup-side weight used to break tie scores.',
        },
        scorer: {
          type: 'object',
          properties: {
            method: {
              type: 'string',
              enum: ['token_set_ratio', 'WRatio', 'token_sort_ratio', 'partial_ratio', 'ratio'],
              default: 'token_set_ratio',
            },
          },
          default: { method: 'token_set_ratio' },
          description: 'The text-similarity algorithm.',
        },
        matching_threshold: {
          type: 'number',
          default: 80,
          description: 'Minimum similarity score (0-100) for two values to count as a match.',
        },
        max_matches_per_row: {
          type: 'integer',
          enum: [1, 3, 5, 10],
          default: 1,
          description: 'How many candidate matches to keep for each row.',
        },
        use_rapidfuzz_processor: {
          type: 'boolean',
          default: true,
          description: 'Applies light text cleanup (case, punctuation) before comparing values.',
        },
        preprocessing_profile: {
          type: 'string',
          enum: ['strict', 'default', 'aggressive', 'custom'],
          default: 'default',
          description: 'How aggressively text is cleaned before matching.',
        },
        stopwords: {
          type: 'array',
          items: { type: 'string' },
          default: null,
          description: 'Words ignored when matching. Only sent when preprocessing_profile is aggressive.',
        },
        custom: {
          type: 'object',
          properties: {
            lowercase: { type: 'boolean', default: true },
            trim: { type: 'boolean', default: true },
            remove_punctuation: { type: 'boolean', default: true },
            remove_stopwords: { type: 'boolean', default: false },
            unicode_normalize: { type: 'boolean', default: false },
            transliterate: { type: 'boolean', default: false },
            stopwords: { type: 'array', items: { type: 'string' }, default: [] },
          },
          default: null,
          description: 'Fine-grained cleanup toggles. Only sent when preprocessing_profile is custom.',
        },
        conflict_resolution: {
          type: 'object',
          properties: {
            strategy: {
              type: 'string', enum: ['highest_score', 'score_gap'], default: 'highest_score',
            },
            min_score_gap: { type: 'number', default: 5 },
            score_gap_type: { type: 'string', enum: ['absolute', 'relative'], default: 'absolute' },
            use_dataset_weight_tiebreak: { type: 'boolean', default: false },
          },
          default: {
            strategy: 'highest_score',
            min_score_gap: 5,
            score_gap_type: 'absolute',
            use_dataset_weight_tiebreak: false,
          },
          description: 'How ties between equally good matches are resolved.',
        },
        output: {
          type: 'object',
          properties: {
            mode: { type: 'string', enum: ['enriched', 'match_table'], default: 'enriched' },
            unmatched_handling: { type: 'string', enum: ['keep', 'drop'], default: 'keep' },
            columns: {
              type: 'object',
              properties: {
                include_match_score: { type: 'boolean', default: true },
                include_match_method: { type: 'boolean', default: true },
                include_matched_source_df: { type: 'boolean', default: true },
                match_column_prefix: { type: 'string', default: 'matched_' },
              },
            },
          },
          default: {
            mode: 'enriched',
            unmatched_handling: 'keep',
            columns: {
              include_match_score: true,
              include_match_method: true,
              include_matched_source_df: true,
              match_column_prefix: 'matched_',
            },
          },
          description: 'Whether to return an enriched table or a dedicated match table, and how '
            + 'added columns are labeled.',
        },
        blocking: {
          type: 'object',
          properties: {
            enabled: { type: 'boolean', default: false },
            strategy: {
              type: 'string', enum: ['first_letter', 'length_bucket'], default: 'first_letter',
            },
            length_bucket_size: { type: 'integer', default: 3 },
            key_normalization: {
              type: 'string', enum: ['lowercase', 'ascii'], default: 'lowercase',
            },
          },
          default: {
            enabled: false,
            strategy: 'first_letter',
            length_bucket_size: 3,
            key_normalization: 'lowercase',
          },
          description: 'Optional speed-up that only compares rows in the same rough bucket first.',
        },
        max_candidate_pairs: {
          type: 'integer',
          default: 1_000_000,
          description: 'Upper limit on how many row-pairs are compared, to keep large joins fast.',
        },
        cache_normalized_strings: {
          type: 'boolean',
          default: true,
          description: 'Performance option — reuses cleaned text across comparisons.',
        },
      },
      required: ['match_keys'],
    },
  },
];

/**
 * One constant per node, named after its id (e.g. `read_csv`, `filter`).
 * This is the only thing a node file should ever import from formData.js.
 */
/* eslint-disable camelcase */
export const {
  read_json,
  read_csv,
  read_excel,
  get_api,
  inspect,
  flatten,
  merge,
  cleaning,
  schema_editor,
  filter,
  aggregation,
  save_file,
  bar_chart,
  line_chart,
  scatter_plot,
  pie_chart,
  heatmap,
  time_series,
  box_plot,
  treemap,
  split_data,
  feature_select,
  preprocess,
  train,
  evaluation,
  predict,
  clustering,
  feature_rank,
  python_code,
  rest_api,
  condition_router,
  fuzzy_join,
} = Object.fromEntries(NODE_SCHEMAS.map((node) => [node.id, node.id]));
/* eslint-enable camelcase */

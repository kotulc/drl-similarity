import { useEffect, useRef, useState } from 'react'
import { useTheme } from 'next-themes'
import styles from './Study.module.css'

const root = (process.env.NEXT_PUBLIC_BASE_PATH || '') + '/assets/results/'
const tabs = ['Frame selection', 'Similarity comparison', 'Appendix']
const groups = ['baseline', 'danger']
// Keep the two group identities stable as the site accent changes.
function usePlotColors() {
  const { resolvedTheme } = useTheme()
  const dark = resolvedTheme && resolvedTheme !== 'light'
  return dark
    ? {
        groups: ['#72baff', '#ffa866'],
        ink: '#e2e8f0',
        neutral: '#202834',
        grid: 'rgba(255,255,255,.15)',
      }
    : { groups: ['#1976d2', '#bd5313'], ink: '#334155', neutral: '#f8fafc', grid: 'rgba(0,0,0,.09)' }
}
const cap = (s) => s[0].toUpperCase() + s.slice(1)
const avg = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null)
const fmt = (n) => (n == null ? '—' : n.toFixed(4))
const sequence = (n) => Array.from({ length: n }, (_, i) => i)
const options = (xs) => Object.fromEntries(xs.map((x) => [x, cap(x)]))

function useFile(file) {
  const [result, store] = useState({})
  useEffect(() => {
    let active = true
    fetch(root + file)
      .then((r) => {
        if (!r.ok) throw Error(file)
        return file.endsWith('.html') ? r.text() : r.json()
      })
      .then((data) => {
        if (active) store({ file, data })
      })
      .catch(() => {
        if (active) store({ file, error: true })
      })
    return () => {
      active = false
    }
  }, [file])
  if (result.file !== file) return null
  return result.error ? false : result.data
}

function Select({ name, values, value, set }) {
  return (
    <label>
      {name}
      <select value={value} onChange={(e) => set(e.target.value)}>
        {Object.entries(values).map(([id, label]) => (
          <option key={id} value={id}>
            {label}
          </option>
        ))}
      </select>
    </label>
  )
}

function Switch({ items, value, set }) {
  return (
    <div className={styles.switch}>
      {items.map((item) => (
        <button key={item} aria-pressed={item === value} onClick={() => set(item)}>
          {item}
        </button>
      ))}
    </div>
  )
}

function Frames({ picks, index, set }) {
  const [mode, view] = useState('Game frame')
  const p = picks[index]
  const stack = mode === 'Model stack'
  return (
    <>
      <p>Review the saved observations used in this study. Both views show the same agent step.</p>
      <div className={styles.frames}>
        <div>
          <div className={styles.row}>
            <b>{p.title}</b>
            <Switch items={['Game frame', 'Model stack']} value={mode} set={view} />
          </div>
          <figure className={styles.viewer}>
            <span>Step {String(p.step).padStart(4, '0')}</span>
            <img
              src={root + index + (stack ? '-stack' : '') + '.png'}
              alt={p.title + ' · ' + mode}
              style={stack ? { width: '92%', height: 'auto' } : {}}
            />
            <small>
              {stack ? 'Oldest → newest' : '160 × 210 px'} · {p.episode}
            </small>
          </figure>
          <div className={styles.row}>
            <button onClick={() => set((index + picks.length - 1) % picks.length)}>← Previous</button>
            <small>
              Pick {index + 1} / {picks.length}
            </small>
            <button onClick={() => set((index + 1) % picks.length)}>Next →</button>
          </div>
        </div>
        <div className={styles.card}>
          <div className={styles.row}>
            <strong>Comparison set</strong>
            <small>6 / 6 picks</small>
          </div>
          {groups.map((g) => (
            <div key={g}>
              <h3>{cap(g)}</h3>
              {picks.map(
                (pick, i) =>
                  pick.group === g && (
                    <button
                      key={i}
                      className={styles.pick}
                      aria-pressed={i === index}
                      onClick={() => set(i)}
                    >
                      <img alt="" src={root + i + '.png'} />
                      <span>
                        {pick.title}
                        <small>
                          {pick.episode} · step {pick.step}
                        </small>
                      </span>
                    </button>
                  ),
              )}
            </div>
          ))}
        </div>
      </div>
    </>
  )
}

function Plot({ traces, layout }) {
  const el = useRef()
  const { ink, grid } = usePlotColors()
  useEffect(() => {
    const node = el.current
    let active = true,
      observer,
      chart
    import('plotly.js-dist-min').then(({ default: P }) => {
      if (!active) return
      chart = P
      P.react(
        node,
        traces,
        {
          autosize: true,
          showlegend: false,
          margin: { l: 58, r: 16, b: 48, t: 16 },
          font: { family: 'system-ui', size: 11, color: ink },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          ...layout,
          xaxis: { gridcolor: grid, zerolinecolor: grid, ...layout.xaxis },
          yaxis: { gridcolor: grid, zerolinecolor: grid, ...layout.yaxis },
        },
        { displayModeBar: false, responsive: true },
      )
      observer = new ResizeObserver(() => {
        if (node.clientWidth) P.Plots.resize(node)
      })
      observer.observe(node)
    })
    return () => {
      active = false
      observer?.disconnect()
      chart?.purge(node)
    }
  }, [traces, layout, ink, grid])
  return <div ref={el} style={{ height: layout.height, width: '100%', minWidth: 0 }} />
}

function MapPlot({ model, picks, index, distance, label }) {
  const { xy, variance, pairs } = model
  const ranked = pairs
    .filter(([a, b]) => a === index || b === index)
    .map(([a, b, start, v]) => ({ i: a === index ? b : a, score: v[-start] }))
    .filter((r) => r.score != null)
    .sort((a, b) => (distance ? 1 : -1) * (a.score - b.score))
  const dots = [...ranked.map((r, j) => ({ ...r, rank: j + 1 })).reverse(), { i: index }]
  const axis = (k) => ({
    title: 'PC ' + (k + 1) + ' · ' + Math.round(100 * variance[k]) + '%',
    showticklabels: false,
  })
  return (
    <>
      <Plot
        traces={[
          {
            type: 'scatter',
            mode: 'markers+text',
            x: dots.map((d) => xy[d.i][0]),
            y: dots.map((d) => xy[d.i][1]),
            text: dots.map((d) => String(d.rank || '●')),
            textfont: { color: 'white' },
            marker: {
              size: dots.map((d) => (d.rank ? 23 : 28)),
              color: dots.map((d) => (d.rank ? '#126abe' : '#172d43')),
              line: { color: 'white', width: 1 },
            },
            hovertext: dots.map(
              (d) => picks[d.i].title + ' · ' + (d.rank ? label + ' ' + fmt(d.score) : 'Reference'),
            ),
            hovertemplate: '%{hovertext}<extra></extra>',
          },
        ]}
        layout={{ height: 280, xaxis: axis(0), yaxis: { ...axis(1), scaleanchor: 'x' } }}
      />
      {ranked.map(({ i, score }, j) => (
        <div key={i} className={styles.rank}>
          <b>{j + 1}</b>
          <span>
            {picks[i].title} · {picks[i].group}
          </span>
          <b>{fmt(score)}</b>
        </div>
      ))}
    </>
  )
}

function differences(vectors, picks, index) {
  return groups.map((group) => {
    const rows = vectors.filter((_, i) => i !== index && picks[i].group === group)
    const values = vectors[index].map((x, i) => [i, x, avg(rows.map((r) => r[i]))])
    return { group, n: rows.length, values, delta: values.map(([, x, m]) => m - x) }
  })
}

function Heat({ map, limit }) {
  const { groups: colors, neutral } = usePlotColors()
  const { group, n, values, delta } = map
  const width = Math.min(delta.length, 2 ** Math.ceil(Math.log2(Math.sqrt(delta.length * 2))))
  const grid = (xs) =>
    sequence(Math.ceil(xs.length / width)).map((i) => xs.slice(i * width, (i + 1) * width))
  return (
    <>
      <h3>
        {cap(group)} · {n} picks · {delta.length} elements
      </h3>
      <Plot
        traces={[
          {
            type: 'heatmap',
            z: grid(delta),
            customdata: grid(values),
            zmin: -(limit || 1),
            zmax: limit || 1,
            y: grid(delta).map((_, i) => i * width),
            colorscale: [
              [0, colors[0]],
              [0.5, neutral],
              [1, colors[1]],
            ],
            xgap: 1,
            ygap: 1,
            showscale: !!limit,
            colorbar: { orientation: 'h', thickness: 9, title: 'Mean − reference', y: -0.28 },
            hovertemplate:
              'Element %{customdata[0]}<br>Reference %{customdata[1]:.5g}<br>Group mean %{customdata[2]:.5g}<br>Difference %{z:+.5g}<extra></extra>',
          },
        ]}
        layout={{
          height: 380,
          margin: { l: 60, r: 15, t: 10, b: 110 },
          yaxis: {
            title: 'Row start',
            autorange: 'reversed',
            tickmode: 'array',
            tickvals: grid(delta)
              .map((_, i) => i * width)
              .filter((_, i) => i % Math.ceil(delta.length / width / 8) === 0),
          },
          xaxis: { title: 'Element offset' },
        }}
      />
    </>
  )
}

function Stats({ models, picks, radius, label, metric, distance }) {
  const { groups: colors } = usePlotColors()
  const steps = sequence(2 * radius + 1).map((i) => i - radius)
  function points(model, filter, ref) {
    const pairs = model.pairs.filter(([a, b]) => filter(a, b))
    return steps.map((t) => {
      const samples = pairs.map(([a, b, start, v]) => [a, b, v[t - start]]).filter((r) => r[2] != null)
      return {
        mean: avg(samples.map((r) => r[2])),
        n: samples.length,
        detail: samples.map(([a, b, v]) => picks[a === ref ? b : a].title + ' · ' + fmt(v)).join('<br>'),
      }
    })
  }
  const columns = ['Within baseline', 'Between groups', 'Within danger'].map((title, k) => ({
    title,
    series: models.map((m) =>
      points(
        m,
        (a, b) => Number(picks[a].group === 'danger') + Number(picks[b].group === 'danger') === k,
      ),
    ),
  }))
  const all = picks.map((p, i) =>
    models.map((m) =>
      groups.map((g) =>
        points(m, (a, b) => (a === i && picks[b].group === g) || (b === i && picks[a].group === g), i),
      ),
    ),
  )
  const vals = all
    .flat(3)
    .map((p) => p.mean)
    .filter((v) => v != null)
  if (!vals.length) return <p>No defined pair scores.</p>
  const lo = Math.min(...vals),
    hi = Math.max(...vals),
    pad = Math.max(0.015, (hi - lo) * 0.12)
  const range =
    metric === 'dot_product'
      ? [lo - pad, hi + pad]
      : distance
        ? [Math.max(0, lo - pad), hi + pad]
        : [Math.max(-1, lo - pad), Math.min(1, hi + pad)]
  return (
    <>
      <h2>Baseline vs. danger</h2>
      <p>
        Each cell averages distinct pairs at one offset. Between groups, each baseline pick is paired
        with every danger pick. Counts decrease at episode boundaries.
      </p>
      <div className={styles.scroll}>
        <table>
          <thead>
            <tr>
              <th rowSpan="2">Offset</th>
              {columns.map((c) => (
                <th key={c.title} colSpan={models.length}>
                  {c.title}
                </th>
              ))}
            </tr>
            <tr>
              {columns.flatMap((c) => models.map((m) => <th key={c.title + m.name}>{cap(m.name)}</th>))}
            </tr>
          </thead>
          <tbody>
            {steps.map((t, j) => (
              <tr key={t} className={t === 0 ? styles.zero : ''}>
                <th>{t > 0 ? '+' + t : t}</th>
                {columns.flatMap((c) =>
                  c.series.map((s, k) => (
                    <td key={c.title + k}>
                      {fmt(s[j].mean)}{' '}
                      <small>
                        {s[j].n} {s[j].n === 1 ? 'pair' : 'pairs'}
                      </small>
                    </td>
                  )),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>Each line averages one pick against the other picks in a group. Hover for individual scores.</p>
      {groups.map((group) => (
        <div key={group}>
          <h2>{cap(group)} picks</h2>
          {groups.map((g, k) => (
            <b key={g} style={{ color: colors[k], marginRight: 20 }}>
              ● {cap(g)} mean
            </b>
          ))}
          <div className={styles.plots}>
            {picks.map(
              (p, i) =>
                p.group === group && (
                  <div key={i}>
                    <h3>{p.title}</h3>
                    {models.map((m, j) => (
                      <div key={m.name}>
                        <small>{cap(m.name)}</small>
                        <Plot
                          traces={all[i][j].map((line, k) => ({
                            type: 'scatter',
                            mode: 'lines+markers',
                            name: cap(groups[k]),
                            line: { color: colors[k] },
                            x: steps,
                            y: line.map((s) => s.mean),
                            text: line.map((s) => s.detail),
                            hovertemplate: '%{fullData.name} · mean %{y:.4f}<br>%{text}<extra></extra>',
                          }))}
                          layout={{
                            height: 235,
                            yaxis: { range, title: label },
                            xaxis: { title: 'Step offset', dtick: Math.max(1, Math.ceil(radius / 3)) },
                          }}
                        />
                      </div>
                    ))}
                  </div>
                ),
            )}
          </div>
        </div>
      ))}
    </>
  )
}

function Comparison({ study, index, set, visible }) {
  const { picks, metrics, layers } = study
  const [choice, choose] = useState('both'),
    [layer, change] = useState(study.defaultLayer)
  const [metric, score] = useState('cosine'),
    [radius, steps] = useState(study.radius)
  const [mode, view] = useState('PCs'),
    [shared, share] = useState(true)
  const names = choice === 'both' ? ['strong', 'weak'] : [choice]
  const files = useResults(names, layer, visible)
  if (!visible) return null
  const distance = ['mean_absolute_difference', 'normalized_euclidean'].includes(metric)
  const models = names
    .filter((n) => files[n])
    .map((name) => {
      const maps = differences(files[name].vectors, picks, index)
      return {
        name,
        ...files[name].scores[metric],
        maps,
        limit: Math.max(...maps.flatMap((m) => m.delta.map(Math.abs))),
      }
    })
  const label = metrics[metric]
  return (
    <>
      <p>See how similarly the selected model layer represents your saved picks.</p>
      <div className={styles.controls}>
        <Select
          name="Checkpoints"
          values={{ both: 'Strong + Weak', ...options(study.models) }}
          value={choice}
          set={choose}
        />
        <Select
          name="Latent layer"
          values={Object.fromEntries(
            Object.entries(layers).map(([k, v]) => [k, k + ' · ' + v.toLocaleString('en-US') + 'D']),
          )}
          value={layer}
          set={change}
        />
        <Select name="Metric" values={metrics} value={metric} set={score} />
        <label>
          ± steps
          <input
            type="number"
            min="0"
            max={study.maxRadius}
            value={radius}
            onChange={(e) => steps(Math.min(study.maxRadius, Math.max(0, Math.floor(+e.target.value))))}
          />
        </label>
      </div>
      <p>
        {metric === 'dot_product'
          ? 'Larger vectors can score higher even with weaker alignment.'
          : 'Closer to ' + (distance ? 0 : 1) + ' means more similar.'}{' '}
        Offset 0 uses the saved stacks. At +1 both recordings advance one step.
      </p>
      {models.length !== names.length ? (
        <p>
          {names.some((n) => files[n] === false)
            ? 'Could not load results. Reload to retry.'
            : 'Loading scores…'}
        </p>
      ) : (
        <>
          <details open>
            <summary>Pick embeddings</summary>
            <div className={styles.row}>
              <Select
                name="Reference pick"
                values={Object.fromEntries(
                  picks.map((p, i) => [
                    i,
                    p.title + ' · ' + p.group + ' · ' + p.episode + ' / ' + p.step,
                  ]),
                )}
                value={index}
                set={(v) => set(+v)}
              />
              <Switch items={['PCs', 'Heatmaps']} value={mode} set={view} />
            </div>
            {mode === 'PCs' ? (
              <p>
                The dark dot is your pick. Numbers rank full-vector scores at offset 0. Each map has its
                own axes. Percentages show variation captured by each component.
              </p>
            ) : (
              <>
                <p>
                  Group mean minus reference for each raw element at offset 0. Blue means lower, orange
                  higher. The reference is excluded.
                </p>
                {models.length > 1 && (
                  <label>
                    <input type="checkbox" checked={shared} onChange={(e) => share(e.target.checked)} />{' '}
                    Share color scale across models
                  </label>
                )}
              </>
            )}
            <div className={styles.models}>
              {models.map((m) => (
                <div key={m.name}>
                  <h3>
                    {cap(m.name)}
                    {mode === 'PCs' ? ' · ' + label : ''}
                  </h3>
                  {mode === 'PCs' ? (
                    <MapPlot model={m} picks={picks} index={index} distance={distance} label={label} />
                  ) : (
                    m.maps.map((map) => (
                      <Heat
                        key={map.group}
                        map={map}
                        limit={shared ? Math.max(...models.map((x) => x.limit)) : m.limit}
                      />
                    ))
                  )}
                </div>
              ))}
            </div>
          </details>
          <Stats
            models={models}
            picks={picks}
            radius={radius}
            label={label}
            metric={metric}
            distance={distance}
          />
        </>
      )}
    </>
  )
}

function useResults(names, layer, visible) {
  const [cache, store] = useState({})
  const keys = names.map((n) => n + '-' + layer)
  useEffect(() => {
    if (!visible) return
    const controller = new AbortController()
    for (const key of keys.filter((k) => cache[k] === undefined)) {
      fetch(root + key + '.json', { signal: controller.signal })
        .then((res) => {
          if (!res.ok) throw Error(key)
          return res.json()
        })
        .then((value) => store((prev) => ({ ...prev, [key]: value })))
        .catch((e) => {
          if (e.name !== 'AbortError') store((prev) => ({ ...prev, [key]: false }))
        })
    }
    return () => controller.abort()
  }, [visible, layer, names.join(',')])
  return Object.fromEntries(names.map((name, i) => [name, cache[keys[i]]]))
}

export default function Study() {
  const study = useFile('study.json'),
    guide = useFile('guide.html')
  const [index, set] = useState(0),
    [tab, open] = useState(0)
  return (
    <div className={styles.shell}>
      <div className={styles.page}>
        <style>{`
          body:has(.${styles.shell}) { overflow: hidden }
          @media (max-width: 600px) {
            nav .site-logo span { font-size: 13px; line-height: 1.2; overflow-wrap: anywhere }
            nav .site-logo img { flex-shrink: 0 }
            nav .navbar-icons { gap: 2px }
            .nextra-nav-container nav { padding-inline: 12px; gap: 4px }
          }
        `}</style>
        <div className={styles.tabs}>
          {tabs.map((title, i) => (
            <button key={title} aria-pressed={tab === i} onClick={() => open(i)}>
              {title}
            </button>
          ))}
        </div>
        <h1>{tabs[tab]}</h1>
        {!study ? (
          <p>{study === false ? 'Cannot load study. Please reload.' : 'Loading study…'}</p>
        ) : (
          <>
            {tab === 0 && <Frames picks={study.picks} index={index} set={set} />}
            <Comparison study={study} index={index} set={set} visible={tab === 1} />
            {tab === 2 && (
              <>
                <p>
                  This published snapshot contains six saved picks. The recording and editing
                  instructions describe the local research dashboard.
                </p>
                {guide ? (
                  <div className={styles.guide} dangerouslySetInnerHTML={{ __html: guide }} />
                ) : (
                  <p>{guide === false ? 'Cannot load Appendix. Please reload.' : 'Loading Appendix…'}</p>
                )}
              </>
            )}
          </>
        )}
      </div>
    </div>
  )
}

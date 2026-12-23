import { useEffect, useRef, useState } from 'react'
import { useTheme } from 'next-themes'
import styles from './Study.module.css'

const root = (process.env.NEXT_PUBLIC_BASE_PATH || '') + '/assets/results/'
const tabs = [
  'Introduction',
  'Frame selection',
  'Similarity comparison',
  'Episode similarity',
  'Episode clusters',
  'Appendix',
]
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
          hoverlabel: {
            bgcolor: ink === '#334155' ? '#ffffff' : '#182331',
            font: { color: ink, size: 13 },
            namelength: -1,
          },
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
              color: dots.map((d) => palette[d.i]),
              line: { color: 'white', width: dots.map((d) => (d.rank ? 1 : 4)) },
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
  return picks.flatMap((pick, j) => {
    if (j === index) return []
    const values = vectors[index].map((x, i) => [i, x, vectors[j][i]])
    return [{ group: pickName(pick, j), values, delta: values.map(([, x, v]) => v - x) }]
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
        {cap(group)} · {delta.length} elements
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
            colorbar: { orientation: 'h', thickness: 9, title: 'Pick − reference', y: -0.28 },
            hovertemplate:
              'Element %{customdata[0]}<br>Reference %{customdata[1]:.5g}<br>Pick %{customdata[2]:.5g}<br>Difference %{z:+.5g}<extra></extra>',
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

const palette = ['#105393', '#1976d2', '#459beb', '#a3380b', '#d4541b', '#ef8937']
const clusterColors = [
  '#440154',
  '#482878',
  '#3e4989',
  '#31688e',
  '#26828e',
  '#1f9e89',
  '#35b779',
  '#6ece58',
  '#b5de2b',
  '#fde725',
]
const clusterColor = (id, k) => clusterColors[Math.round((9 * (id - 1)) / Math.max(1, k - 1))]
const pickName = (p, i) => cap(p.group) + ' ' + (1 + (i % 3)) + ' · ' + p.title
const isDistance = (m) => ['mean_absolute_difference', 'normalized_euclidean'].includes(m)
function series(picks, indices, means) {
  const sets = means
    ? groups.map((g) => indices.filter((i) => picks[i].group === g)).filter((ids) => ids.length)
    : indices.map((i) => [i])
  return sets.map((ids) => {
    const i = ids[0],
      group = picks[i].group
    return {
      ids,
      group,
      color: means ? palette[group === 'baseline' ? 1 : 4] : palette[i],
      name: means ? cap(group) + ' mean' : pickName(picks[i], i),
    }
  })
}
const available = (xs) => xs.filter(Number.isFinite)
function scoreTrace(line, x, y, focus) {
  const active = focus === line.name
  return {
    name: line.name,
    x,
    y,
    mode: 'lines+markers',
    opacity: !focus || active ? 1 : 0.45,
    line: { color: line.color, width: active ? 1.1 : 0.8 },
    marker: { color: line.color, size: active ? 2 : 1.5 },
    hovertemplate: line.name + ' · %{y:.4f}<extra></extra>',
  }
}
function Focus({ lines, focus, set, only, toggle }) {
  return (
    <div className={styles.row}>
      <Select
        name="Focus line"
        value={focus}
        set={set}
        values={{ '': 'All lines', ...Object.fromEntries(lines.map((l) => [l.name, l.name])) }}
      />
      <label>
        <input
          type="checkbox"
          checked={only}
          disabled={!focus}
          onChange={(e) => toggle(e.target.checked)}
        />{' '}
        Only show focused line
      </label>
    </div>
  )
}
function Magnitudes({ models, picks, index, means }) {
  const lines = series(
    picks,
    sequence(picks.length).filter((i) => i !== index),
    means,
  )
  return (
    <details open>
      <summary>Embedding magnitude</summary>
      <p>L2 length at offset 0. Set means average individual lengths with the reference excluded.</p>
      <table>
        <thead>
          <tr>
            <th>Pick</th>
            {models.map((m) => (
              <th key={m.name}>{cap(m.name)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[{ name: 'Reference / ' + pickName(picks[index], index), ids: [index] }, ...lines].map(
            (l) => (
              <tr key={l.name}>
                <td>{l.name}</td>
                {models.map((m) => (
                  <td key={m.name}>{fmt(avg(l.ids.map((i) => m.lengths[i])))}</td>
                ))}
              </tr>
            ),
          )}
        </tbody>
      </table>
    </details>
  )
}

function Stats({ models, picks, radius, label, index, means }) {
  const [focus, set] = useState(''),
    [only, toggle] = useState(false)
  const lines = series(
    picks,
    sequence(picks.length).filter((i) => i !== index),
    means,
  )
  const x = sequence(radius * 2 + 1).map((i) => i - radius)
  const charts = models.map((model) => {
    const targets = []
    for (const [a, b, start, v] of model.pairs)
      if (a === index || b === index) targets[a === index ? b : a] = { start, v }
    return lines.map((l) => {
      const values = x.map((t) => avg(available(l.ids.map((i) => targets[i].v[t - targets[i].start]))))
      const trace = scoreTrace(l, x, values, focus)
      trace.marker.size = x.map((t) => (t === 0 ? 9 : 4))
      trace.line.width = l.name === focus ? 2.5 : 1.5
      return trace
    })
  })
  const scores = available(charts.flatMap((ts) => ts.flatMap((t) => t.y)))
  const lo = Math.min(...scores),
    hi = Math.max(...scores),
    pad = Math.max(0.005, (hi - lo) * 0.1)
  return (
    <>
      <h2>Scores against {picks[index].title}</h2>
      <p>
        {means
          ? 'Each set averages available scores against the reference.'
          : 'Each line compares the reference with one other pick.'}{' '}
        Self-comparisons are excluded.
      </p>
      <Focus {...{ lines, focus, set, only, toggle }} />
      <div className={styles.models}>
        {models.map((m, k) => (
          <div key={m.name}>
            <h3>{cap(m.name)}</h3>
            <Plot
              traces={charts[k].filter((t) => !only || !focus || focus === t.name)}
              layout={{
                height: 400,
                showlegend: true,
                legend: { orientation: 'h', y: -0.22 },
                hovermode: 'x unified',
                xaxis: { title: 'Offset from saved step', range: [-radius - 0.2, radius + 0.2] },
                yaxis: { title: label, range: scores.length ? [lo - pad, hi + pad] : undefined },
              }}
            />
          </div>
        ))}
      </div>
      <details>
        <summary>Scores by offset</summary>
        <div className={styles.scroll}>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Comparison</th>
                {x.map((t) => (
                  <th key={t}>{t}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {charts.map((ts, k) =>
                ts.map((t) => (
                  <tr key={k + t.name}>
                    <td>{cap(models[k].name)}</td>
                    <td>{t.name}</td>
                    {t.y.map((v, i) => (
                      <td key={i}>{fmt(v)}</td>
                    ))}
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </div>
      </details>
    </>
  )
}

function Slider({ name, min = 0, max, value, set }) {
  return (
    <label className={styles.slider}>
      {name} <b>{value}</b>
      <input type="range" min={min} max={max} value={value} onChange={(e) => set(+e.target.value)} />
    </label>
  )
}

function Trajectory({ data, lines, focus, step, k, means }) {
  const { ink } = usePlotColors()
  const [mode, view] = useState('Pick paths'),
    [radius, span] = useState(10),
    [offset, move] = useState(0),
    [history, trail] = useState(10)
  const { xy, variance, paths } = data,
    [labels] = data.clusters[k]
  const picks = mode === 'Pick paths',
    r = picks ? radius : 0
  function coords(points) {
    return { x: points.map((p) => p[0]), y: points.map((p) => p[1]) }
  }
  const traces = [
    {
      ...coords(xy),
      mode: 'markers',
      name: 'Full episode',
      showlegend: false,
      marker: { color: labels.map((id) => clusterColor(id, k)), size: 5, opacity: 0.2 },
      text: labels.map((id, t) => 'Step ' + t + ' · C' + id),
      hovertemplate: '%{text}<extra></extra>',
    },
  ]
  if (!picks)
    traces.push({
      ...coords(xy),
      mode: 'lines',
      line: { color: ink, width: 1.4 },
      opacity: 0.38,
      name: 'Episode path',
      hoverinfo: 'skip',
    })
  const order = lines
    .map((_, i) => i)
    .filter((i) => i !== focus)
    .concat(focus)
  for (const i of order) {
    const { ids, color, name } = lines[i],
      selected = i === focus
    const points = [],
      times = []
    for (let t = -r; t <= r; t++) {
      const group = ids.map((j) => paths[j][1][t - paths[j][0]]).filter(Boolean)
      if (!group.length) continue
      points.push([0, 1].map((axis) => avg(group.map((p) => p[axis]))))
      times.push(t)
    }
    const legendgroup = String(i)
    traces.push({
      ...coords(points),
      mode: 'lines+markers',
      legendgroup,
      name,
      legendrank: selected ? 1 : 100,
      opacity: selected ? 1 : 0.55,
      line: { color, width: selected ? 3.5 : 1.4 },
      marker: { color, size: times.map((t) => (t === 0 && !selected ? 9 : 0)) },
      text: times.map((t) => 'Offset ' + t),
      hovertemplate: '%{text}<br>PC1 %{x:.3f} · PC2 %{y:.3f}<extra>%{fullData.name}</extra>',
    })
    if (picks && offset && times.includes(offset))
      traces.push({
        ...coords([points[times.indexOf(offset)]]),
        mode: 'markers',
        showlegend: false,
        legendgroup,
        hoverinfo: 'skip',
        marker: { symbol: 'circle-open', color, size: selected ? 14 : 9, line: { width: 2 } },
      })
    if (selected) {
      const point = points[times.indexOf(0)]
      traces.push({
        ...coords([point]),
        mode: 'markers+text',
        showlegend: false,
        legendgroup,
        text: [name.split(' · ')[0]],
        textposition: point[1] > 0 ? 'bottom center' : 'top center',
        marker: { symbol: 'diamond', color, size: 16, line: { color: ink, width: 2 } },
        hovertemplate: name + '<extra></extra>',
      })
    }
  }
  if (history && step)
    traces.push({
      ...coords(xy.slice(Math.max(0, step - history), step + 1)),
      name: 'Recent steps',
      mode: 'lines',
      line: { color: ink, width: 2.5 },
      hoverinfo: 'skip',
    })
  traces.push({
    ...coords([xy[step]]),
    mode: 'markers',
    name: 'Episode cursor',
    marker: { symbol: 'circle', color: '#ff1493', size: 18, line: { color: ink, width: 3 } },
    hovertemplate: 'Step ' + step + ' · C' + labels[step] + '<extra></extra>',
  })
  const all = xy.concat(paths.flatMap((p) => p[1]))
  function axis(i) {
    const values = all.map((p) => p[i]),
      lo = Math.min(...values),
      hi = Math.max(...values),
      pad = (hi - lo) * 0.1 || 1
    return {
      title: 'PC' + (i + 1) + ' · ' + (variance[i] * 100).toFixed(1) + '% variance',
      range: [lo - pad, hi + pad],
      constrain: 'domain',
    }
  }
  return (
    <>
      <h2>Latent trajectories</h2>
      <Switch items={['Pick paths', 'Episode path']} value={mode} set={view} />
      <p>
        <b>{lines[focus].name}</b> · Step {step} · C{labels[step]} · PC1 {fmt(xy[step][0])} · PC2{' '}
        {fmt(xy[step][1])}
      </p>
      <p>
        {picks
          ? 'The bold path follows the highlighted reference. Move Inspect offset to compare positions around each saved step.'
          : 'The selected recording moves past fixed reference markers.'}{' '}
        The magenta circle follows Episode step.
      </p>
      <div className={styles.row}>
        {sequence(k).map((i) => (
          <span key={i}>
            <b style={{ color: clusterColor(i + 1, k) }}>●</b> C{i + 1}
          </span>
        ))}
      </div>
      <Plot
        traces={traces}
        layout={{
          height: 550,
          showlegend: true,
          legend: { orientation: 'h', y: -0.17 },
          xaxis: axis(0),
          yaxis: { ...axis(1), scaleanchor: 'x' },
          hovermode: 'closest',
        }}
      />
      <div className={styles.row}>
        {picks && (
          <>
            <Slider
              name="Steps either side of each pick"
              min={1}
              max={50}
              value={radius}
              set={(v) => {
                span(v)
                move(Math.min(v, Math.max(-v, offset)))
              }}
            />
            <Slider name="Inspect offset" min={-radius} max={radius} value={offset} set={move} />
          </>
        )}
        <Slider name="Trajectory history" max={xy.length - 1} value={history} set={trail} />
      </div>
      <p>
        Faint dots show all episode steps by cluster. PCA and K-means use the full episode’s layer
        activations. {means ? 'Set paths average positions at each available offset.' : ''}
      </p>
    </>
  )
}
function Episodes({ study, clusters, means, setMeans }) {
  const [episode, select] = useState(study.picks[0].episode),
    [model, choose] = useState('strong'),
    [layer, change] = useState(study.defaultLayer),
    [metric, score] = useState('cosine')
  const [enabled, enable] = useState(study.picks.map(() => true)),
    [k, count] = useState(4)
  const data = useFile('episode-' + episode + '-' + model + '-' + layer + '.json')
  return (
    <>
      <p>
        {clusters
          ? 'Explore the full episode in the selected layer’s activation space.'
          : 'Each checked pick stays fixed while the selected recording advances.'}
      </p>
      <div className={styles.controls}>
        <Select
          name="Recorded episode"
          values={Object.fromEntries(Object.keys(study.episodes).map((n) => [n, n]))}
          value={episode}
          set={select}
        />
        <Select name="Checkpoint" values={options(study.models)} value={model} set={choose} />
        <Select
          name="Latent layer"
          values={Object.fromEntries(
            Object.entries(study.layers).map(([l, d]) => [l, l + ' · ' + d + 'D']),
          )}
          value={layer}
          set={change}
        />
        <Select name="Metric" values={study.metrics} value={metric} set={score} />
      </div>
      {!clusters && (
        <div className={styles.models}>
          {groups.map((g) => (
            <fieldset className={styles.set} key={g}>
              <legend>{cap(g)} references</legend>
              {study.picks.map(
                (p, i) =>
                  p.group === g && (
                    <label key={i}>
                      <input
                        type="checkbox"
                        checked={enabled[i]}
                        onChange={() => enable(enabled.map((v, j) => (j === i ? !v : v)))}
                      />{' '}
                      {p.title} · {p.step}
                    </label>
                  ),
              )}
            </fieldset>
          ))}
        </div>
      )}
      {data ? (
        <EpisodeCharts
          key={episode}
          {...{ study, episode, metric, data, means, setMeans, clusters, k, count, enabled }}
        />
      ) : (
        <p>
          {data === false
            ? 'Recording results unavailable. Reload to retry.'
            : 'Loading recording results…'}
        </p>
      )}
    </>
  )
}
function Mean({ means, setMeans }) {
  return (
    <label>
      <input
        type="checkbox"
        role="switch"
        checked={means}
        onChange={(e) => setMeans(e.target.checked)}
      />{' '}
      Mean similarity
    </label>
  )
}
function EpisodeCharts({ study, episode, metric, data, means, setMeans, clusters, k, count, enabled }) {
  const { rewards, lives } = study.episodes[episode],
    last = rewards.length - 1
  const [step, jump] = useState(0)
  const [selected, set] = useState(''),
    [only, toggle] = useState(false)
  const { ink, grid } = usePlotColors(),
    distance = isDistance(metric)
  const ids = sequence(study.picks.length).filter((i) => clusters || enabled[i])
  const lines = series(study.picks, ids, means)
  if (!lines.length) return <p>Check a reference pick to compare it with the episode.</p>
  const focus = lines.some((l) => l.name === selected) ? selected : clusters ? lines[0].name : ''
  const idx = lines.findIndex((l) => l.name === focus)
  const x = sequence(last + 1),
    [labels, assigned] = data.clusters[k]
  const values = lines.map((l) =>
    x.map((t) => avg(available(l.ids.map((i) => data.scores[metric][i][t])))),
  )
  function best(v) {
    const xs = available(v)
    return xs.length ? (distance ? Math.min(...xs) : Math.max(...xs)) : null
  }
  const gap = x.map((_, j) => {
    const a = clusters
      ? values[idx][j]
      : best(lines.map((l, i) => (l.group === 'danger' ? values[i][j] : null)))
    const b = best(
      lines.map((l, i) => ((clusters ? i !== idx : l.group === 'baseline') ? values[i][j] : null)),
    )
    return a == null || b == null ? null : distance ? b - a : a - b
  })
  const annotations = [
    ['Reward', x.filter((t) => rewards[t] > 0), '#009877', 'triangle-up'],
    ['Life lost', x.filter((t) => t > 0 && lives[t] < lives[t - 1]), '#d74c68', 'x'],
  ]
  const traces = annotations.map(([name, steps, color, symbol], i) => ({
    name,
    mode: 'markers',
    x: steps,
    y: steps.map(() => i),
    marker: { color, symbol, size: 10 },
    showlegend: false,
    hovertemplate: name + ' · %{x}<extra></extra>',
  }))
  if (clusters)
    traces.push({
      x,
      y: x.map(() => 2),
      mode: 'markers',
      marker: { symbol: 'square', size: 7, color: x.map((t) => clusterColor(labels[t], k)) },
      showlegend: false,
      text: x.map((t) => 'C' + labels[t]),
      hovertemplate: '%{text} · %{x}<extra></extra>',
    })
  lines.forEach((l, i) => {
    if (only && focus && focus !== l.name) return
    traces.push({
      ...scoreTrace(l, x, values[i], focus),
      yaxis: 'y2',
      opacity: focus && i !== idx ? 0.6 : 1,
    })
  })
  for (const sign of [1, -1])
    traces.push({
      x,
      y: gap.map((v) => (v == null ? null : sign * Math.max(0, v * sign))),
      mode: 'lines',
      line: { width: 0, color: sign > 0 ? '#e27136' : '#2985cd' },
      fill: 'tozeroy',
      yaxis: 'y3',
      showlegend: false,
      hoverinfo: 'skip',
    })
  traces.push({
    x,
    y: gap,
    name: clusters ? 'Lead' : 'Danger advantage',
    mode: x.length === 1 ? 'markers' : 'lines',
    line: { color: ink, width: 1 },
    yaxis: 'y3',
    showlegend: false,
  })
  const timeline = (
    <>
      <Plot
        traces={traces}
        layout={{
          height: 570,
          hovermode: 'x unified',
          showlegend: true,
          legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' },
          margin: { l: 92, r: 18, t: 16, b: 48 },
          xaxis: { title: 'Agent step', anchor: 'y3', range: [-0.5, last + 0.5] },
          yaxis: {
            domain: [0.83, 1],
            tickvals: [0, 1, 2],
            ticktext: ['Reward', 'Life lost', 'Cluster'],
            range: [-0.5, clusters ? 2.5 : 1.5],
          },
          yaxis2: {
            domain: [0.36, 0.78],
            title: study.metrics[metric],
            gridcolor: grid,
            automargin: true,
          },
          yaxis3: {
            domain: [0, 0.29],
            title: clusters ? 'Lead' : 'Difference',
            gridcolor: grid,
            zerolinecolor: ink,
          },
          shapes: [
            {
              type: 'line',
              x0: step,
              x1: step,
              yref: 'paper',
              y0: 0,
              y1: 1,
              line: { color: ink, dash: 'dash', width: 1 },
            },
          ],
        }}
      />
      <p>
        {clusters
          ? 'Positive lead favors the highlighted reference over the closest other reference.'
          : 'Positive values favor danger. Negative values favor baseline. The gap compares ' +
            (means ? 'set means' : 'the best available scores') +
            '.'}{' '}
        {distance ? 'Lower raw scores are closer.' : 'Higher raw scores rank first.'}
      </p>
      <div className={styles.inspector}>
        <div
          className={styles.frame}
          role="img"
          aria-label={`Frogger frame at step ${step} in ${episode}`}
          style={{
            backgroundImage: `url("${root}frames-${episode}-${Math.floor(step / 100)}.webp")`,
            backgroundPosition: `${((step % 10) * 100) / 9}% ${((Math.floor(step / 10) % 10) * 100) / 9}%`,
          }}
        />
        <div>
          <b>
            Step {step} · Reward {rewards[step]} · Lives {lives[step]}{' '}
            {clusters ? ' · Cluster C' + labels[step] : ''}
          </b>
          {lines.map((l, i) => (
            <div key={l.name} className={styles.rank}>
              <b style={{ color: l.color }}>●</b>
              {l.name}
              {clusters && !means ? ' · C' + assigned[l.ids[0]] : ''}
              <b>{fmt(values[i][step])}</b>
            </div>
          ))}
        </div>
      </div>
    </>
  )
  return (
    <>
      <fieldset className={styles.set}>
        <legend>Display options</legend>
        <div className={styles.displayOptions}>
          <Select
            name={means ? 'Highlighted set' : 'Highlighted pick'}
            values={{
              ...(!clusters ? { '': 'All lines' } : {}),
              ...Object.fromEntries(lines.map((l) => [l.name, l.name])),
            }}
            value={focus}
            set={set}
          />
          <Mean {...{ means, setMeans }} />
          <label>
            <input
              type="checkbox"
              disabled={!focus}
              checked={!!focus && only}
              onChange={(e) => toggle(e.target.checked)}
            />{' '}
            Only show highlighted line
          </label>
          {clusters && (
            <Select
              name="Clusters"
              values={Object.fromEntries(sequence(9).map((i) => [i + 2, i + 2]))}
              value={k}
              set={(v) => count(+v)}
            />
          )}
        </div>
      </fieldset>
      <details open>
        <summary>Episode timeline</summary>
        {timeline}
      </details>
      <Slider
        name={clusters ? 'Episode step' : 'Inspect step'}
        min={0}
        max={last}
        value={step}
        set={jump}
      />
      {!clusters && (
        <details open>
          <summary>Embedding magnitude</summary>
          <p>
            Episode L2 length at step {step} is <strong>{fmt(data.magnitudes[step])}</strong>. Dashed
            lines show fixed reference lengths.
          </p>
          <Plot
            traces={[
              {
                x,
                y: x.map((t) => data.magnitudes[t]),
                name: 'Episode',
                mode: 'lines+markers',
                marker: { size: 2 },
                line: { color: ink, width: 1.4 },
              },
              ...lines.map((l) => ({
                x,
                y: x.map(() => avg(l.ids.map((i) => data.referenceLengths[i]))),
                name: l.name,
                mode: 'lines',
                line: { color: l.color, dash: 'dash', width: 1.3 },
              })),
            ]}
            layout={{
              height: 340,
              hovermode: 'x unified',
              showlegend: true,
              legend: { orientation: 'h', y: -0.28 },
              xaxis: { title: 'Episode step' },
              yaxis: { title: 'L2 length' },
              shapes: [
                {
                  type: 'line',
                  x0: step,
                  x1: step,
                  y0: 0,
                  y1: 1,
                  yref: 'paper',
                  line: { width: 1, color: ink },
                },
              ],
            }}
          />
        </details>
      )}
      {clusters && <Trajectory {...{ data, lines, step, k, means }} focus={idx} />}
    </>
  )
}

function Comparison({ study, index, set, visible, means, setMeans }) {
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
        lengths: files[name].vectors.map((v) => Math.hypot(...v)),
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
          <div className={styles.row}>
            <Select
              name="Reference pick"
              values={Object.fromEntries(
                picks.map((p, i) => [i, p.title + ' · ' + p.group + ' · ' + p.episode + ' / ' + p.step]),
              )}
              value={index}
              set={(v) => set(+v)}
            />
            <Mean {...{ means, setMeans }} />
          </div>
          <Magnitudes {...{ models, picks, index, means }} />
          <Stats key={index + '-' + means} {...{ models, picks, radius, label, index, means }} />
          <details open>
            <summary>Pick embeddings</summary>
            <div className={styles.row}>
              <Switch items={['PCs', 'Heatmaps']} value={mode} set={view} />
            </div>
            {mode === 'PCs' ? (
              <p>
                The outlined dot is your pick. Numbers rank full-vector scores at offset 0. Each map has
                its own axes. Percentages show variation captured by each component.
              </p>
            ) : (
              <>
                <p>
                  Pick minus reference for each raw element at offset 0. Blue means lower, orange higher.
                  The reference is excluded.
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

export default function Study({ tab = 0 }) {
  const study = useFile('study.json'),
    guide = useFile(tab === 0 ? 'introduction.html' : 'guide.html')
  const [index, choosePick] = useState(0),
    [means, chooseMeans] = useState(false)
  useEffect(() => {
    if (!study) return
    const saved = Number(sessionStorage.getItem('frogger.pick'))
    if (study.picks[saved]) choosePick(saved)
    chooseMeans(sessionStorage.getItem('frogger.means') === 'true')
  }, [study])
  function set(i) {
    choosePick(i)
    sessionStorage.setItem('frogger.pick', String(i))
  }
  function setMeans(value) {
    chooseMeans(value)
    sessionStorage.setItem('frogger.means', String(value))
  }
  return (
    <div className={styles.shell}>
      <div className={styles.page}>
        <style>{`
          @media (max-width: 600px) {
            nav .site-logo span { font-size: 13px; line-height: 1.2; overflow-wrap: anywhere }
            nav .site-logo img { flex-shrink: 0 }
            nav .navbar-icons { gap: 2px }
            .nextra-nav-container nav { padding-inline: 12px; gap: 4px }
          }
        `}</style>
        <div className={styles.tabs}>
          {tabs.map((title, i) => (
            <a
              key={title}
              aria-current={tab === i ? 'page' : undefined}
              href={
                (process.env.NEXT_PUBLIC_BASE_PATH || '') +
                '/' +
                (i ? title.toLowerCase().replaceAll(' ', '-') + '/' : '')
              }
            >
              {title}
            </a>
          ))}
        </div>
        <h1>{tabs[tab]}</h1>
        {!study ? (
          <p>{study === false ? 'Cannot load study. Please reload.' : 'Loading study…'}</p>
        ) : (
          <>
            {tab === 0 &&
              (guide ? (
                <div className={styles.guide} dangerouslySetInnerHTML={{ __html: guide }} />
              ) : (
                <p>
                  {guide === false
                    ? 'Cannot load introduction. Please reload.'
                    : 'Loading introduction...'}
                </p>
              ))}
            {tab === 1 && <Frames picks={study.picks} index={index} set={set} />}
            <Comparison
              study={study}
              index={index}
              set={set}
              visible={tab === 2}
              {...{ means, setMeans }}
            />
            {(tab === 3 || tab === 4) && (
              <Episodes key={tab} clusters={tab === 4} {...{ study, means, setMeans }} />
            )}
            {tab === 5 && (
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

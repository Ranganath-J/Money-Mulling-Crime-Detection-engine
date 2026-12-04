import type { ComponentScores } from '../types/api'

const BASE_WEIGHTS: Record<string, number> = {
  transaction_classifier: 0.4,
  anomaly_detector: 0.2,
  gnn_detector: 0.4,
}

export type ActiveWeightBreakdown = {
  effectiveWeights: Record<string, number>
  formulaText: string | null
}

/**
 * Computes reweighted model weights and a human-readable score calculation line
 * matching the backend fusion formula (rebalancing across available components).
 */
export function describeScoreCalculation(
  componentScores: ComponentScores | undefined,
  finalScore: number | null | undefined
): ActiveWeightBreakdown {
  if (!componentScores) {
    return { effectiveWeights: {}, formulaText: null }
  }

  const active = Object.entries(BASE_WEIGHTS).filter(
    ([key]) => typeof componentScores[key] === 'number' && Number.isFinite(componentScores[key])
  )
  const totalActiveWeight = active.reduce((sum, [, weight]) => sum + weight, 0)
  if (totalActiveWeight <= 0) {
    return { effectiveWeights: {}, formulaText: null }
  }

  const effectiveWeights: Record<string, number> = {}
  const terms: string[] = []
  let computed = 0
  for (const [key, baseWeight] of active) {
    const share = baseWeight / totalActiveWeight
    effectiveWeights[key] = share
    const score = componentScores[key] as number
    computed += share * score
    terms.push(`${Math.round(share * 100)}% × ${score.toFixed(1)}`)
  }

  const resolvedScore = finalScore ?? Math.round(computed * 10) / 10
  return {
    effectiveWeights,
    formulaText: `${terms.join(' + ')} = ${resolvedScore.toFixed(1)} / 100`,
  }
}

import { expect, test } from '@playwright/test'

test('iris auto run through the web UI', async ({ page }) => {
  const shots = 'e2e/screenshots'
  await page.goto('/projects')
  await expect(page.getByRole('heading', { name: 'Projects' })).toBeVisible()
  await page.screenshot({ path: `${shots}/00-projects.png` })
  await page.getByPlaceholder('e.g. Churn prediction').fill('Iris e2e')
  await page.getByRole('button', { name: 'Create' }).click()
  await expect(page.getByRole('heading', { name: 'Iris e2e' })).toBeVisible()
  await page.getByRole('button', { name: 'Add builtin' }).click()
  await expect(page.getByText(/ds_/).first()).toBeVisible()
  await page.screenshot({ path: `${shots}/01-project.png` })

  await page.getByText(/^ds_/).first().click()
  await expect(page.getByRole('heading', { name: '150 rows' })).toBeVisible()
  await page.getByRole('button', { name: 'Profile', exact: true }).click()
  await expect(page.getByText('ordered rows')).toBeVisible()
  await page.screenshot({ path: `${shots}/02-profile.png` })

  await page.getByRole('button', { name: 'Run AERIS' }).click()
  await page.getByPlaceholder(/predict which customers/).fill('predict the species')
  await page.screenshot({ path: `${shots}/03-wizard.png` })
  await page.getByRole('button', { name: 'Start run' }).click()

  await expect(page.getByText('Agent', { exact: true })).toBeVisible()
  await expect(page.getByText('profile_dataset').first()).toBeVisible({ timeout: 120_000 })
  await page.screenshot({ path: `${shots}/04-cockpit-running.png` })
  await expect(page.getByText(/final model mv_/)).toBeVisible({ timeout: 480_000 })
  await expect(page.getByText('done', { exact: true }).first()).toBeVisible()
  await page.screenshot({ path: `${shots}/05-cockpit-done.png` })

  await page.getByRole('button', { name: 'Inspector' }).click()
  await expect(page.getByRole('tab', { name: 'Leaderboard' })).toBeVisible()
  await page.screenshot({ path: `${shots}/05b-leaderboard.png` })
  await page.getByRole('tab', { name: 'Search tree', exact: true }).click()
  await expect(page.locator('.react-flow__node').first()).toBeVisible()
  await page.screenshot({ path: `${shots}/06-search-tree.png` })
  await page.getByRole('tab', { name: 'Report', exact: true }).click()
  await expect(page.getByRole('heading', { name: '1. Executive summary' })).toBeVisible()
  await page.screenshot({ path: `${shots}/07-report.png` })

  await page.getByText(/final model mv_/).click()
  await expect(page.getByRole('heading', { name: 'Model card', exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Predict', exact: true }).click()
  await expect(page.getByText(/→ (setosa|versicolor|virginica)/)).toBeVisible()
  await page.screenshot({ path: `${shots}/08-model.png` })
})

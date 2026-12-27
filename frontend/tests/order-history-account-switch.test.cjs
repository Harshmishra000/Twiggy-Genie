const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const test = require('node:test')
const vm = require('node:vm')

const appPath = path.resolve(__dirname, '../src/App.jsx')
const appSource = fs.readFileSync(appPath, 'utf8')
const guardDeclaration = appSource.match(
  /function canApplyOrderHistoryResponse[\s\S]*?\n}/
)

assert.ok(guardDeclaration, 'App.jsx must define the order-history response guard')
const canApplyOrderHistoryResponse = vm.runInNewContext(
  `${guardDeclaration[0].replace(/^export\s+/, '')}; canApplyOrderHistoryResponse`
)

test('rejects a history response invalidated by logout or account switch', () => {
  assert.equal(canApplyOrderHistoryResponse(4, 5, 'user-a-token', 'user-a-token'), false)
})

test('rejects a response when the active authentication token changes', () => {
  assert.equal(canApplyOrderHistoryResponse(4, 4, 'user-a-token', 'user-b-token'), false)
})

test('a delayed User A response cannot render after logout and User B login', async () => {
  let resolveUserA
  const userAResponse = new Promise(resolve => { resolveUserA = resolve })
  const activeSession = { requestId: 4, token: 'user-a-token' }
  let visibleOrders = []
  const renderWhenCurrent = async () => {
    const orders = await userAResponse
    if (canApplyOrderHistoryResponse(
      4,
      activeSession.requestId,
      'user-a-token',
      activeSession.token
    )) {
      visibleOrders = orders
    }
  }
  const pendingRender = renderWhenCurrent()

  activeSession.requestId += 1
  activeSession.token = ''
  visibleOrders = []
  activeSession.requestId += 1
  activeSession.token = 'user-b-token'
  resolveUserA([{ order_id: 'ORD-USER-A' }])
  await pendingRender

  assert.deepEqual(visibleOrders, [])
})

test('accepts a response only for the current request and current token', () => {
  assert.equal(canApplyOrderHistoryResponse(4, 4, 'user-a-token', 'user-a-token'), true)
  assert.equal(canApplyOrderHistoryResponse(4, 4, '', ''), false)
})

test('App.jsx guards successful and failed history responses with the same request identity', () => {
  assert.match(appSource, /const isCurrentRequest = \(\) => canApplyOrderHistoryResponse\(/)
  assert.match(appSource, /if \(isCurrentRequest\(\)\) \{\s*setOrderHistory\(/)
  assert.match(appSource, /if \(isCurrentRequest\(\)\) \{\s*setOrderHistoryError\(/)
})

test('logout clears history, loading, error, and invalidates pending requests', () => {
  const start = appSource.indexOf('  function logout() {')
  const end = appSource.indexOf('\n  const userCity', start)
  const logoutBody = appSource.slice(start, end)

  assert.ok(start >= 0 && end > start, 'logout handler must be present')
  assert.match(logoutBody, /orderHistoryRequestId\.current \+= 1/)
  assert.match(logoutBody, /setOrderHistory\(\[\]\)/)
  assert.match(logoutBody, /setOrderHistoryLoading\(false\)/)
  assert.match(logoutBody, /setOrderHistoryError\(''\)/)
  assert.match(logoutBody, /setActiveSection\('home'\)/)
})

test('a successful login clears prior history before showing the new user', () => {
  const start = appSource.indexOf('  async function handleAuth(event) {')
  const end = appSource.indexOf('\n  async function sendMessage', start)
  const authBody = appSource.slice(start, end)

  assert.ok(start >= 0 && end > start, 'login handler must be present')
  assert.match(authBody, /orderHistoryRequestId\.current \+= 1/)
  assert.match(authBody, /setOrderHistory\(\[\]\)/)
  assert.match(authBody, /setOrderHistoryLoading\(false\)/)
  assert.match(authBody, /setOrderHistoryError\(''\)/)
  assert.match(authBody, /setActiveSection\('home'\)/)
})

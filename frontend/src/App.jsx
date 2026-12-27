import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './App.css'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const CITY_OPTIONS = ['Pune', 'Mumbai', 'Bengaluru', 'Delhi', 'Hyderabad', 'Chennai']
const AGENT_PROGRESS_MESSAGES = [
  'Checking food options...',
  'Matching your preferences...',
  'Putting together a clear reply...'
]

function currency(value) {
  const amount = Number(value)
  return Number.isFinite(amount) ? `₹${amount}` : 'Price unavailable'
}

const commonsImageCache = new Map()
const failedCommonsImageKeys = new Set()
const imageVariantWords = new Set(['large', 'small', 'regular', 'special', 'combo', 'plate', 'food', 'dish'])

function safeImageText(value) {
  return String(value || '').replace(/<[^>]*>/g, ' ').replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&').replace(/&quot;/gi, '"').replace(/&#39;|&apos;/gi, "'")
    .replace(/\s+/g, ' ').trim()
}

function hasReusableLicense(shortName) {
  return /^(?:CC0|CC BY(?:-SA)?(?:\s|$)|Creative Commons Attribution(?:-ShareAlike)?|Public domain|PD(?:-|\s|$))/i.test(
    String(shortName || '').trim()
  )
}

function imageNameTokens(value) {
  return [...new Set(String(value || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim().split(/\s+/)
    .filter(token => token && !imageVariantWords.has(token)))]
}

function findCommonsImage(cacheKey, dishName, cuisine) {
  if (commonsImageCache.has(cacheKey)) return commonsImageCache.get(cacheKey)
  const requiredTokens = imageNameTokens(dishName)
  if (!requiredTokens.length) return Promise.resolve(null)

  const params = new URLSearchParams({
    action: 'query', format: 'json', origin: '*', generator: 'search', gsrnamespace: '6',
    gsrsearch: `filetype:bitmap "${dishName}" ${cuisine || ''} food India`, gsrlimit: '12',
    prop: 'imageinfo', iiprop: 'url|extmetadata', iiurlwidth: '720'
  })
  const request = fetch(`https://commons.wikimedia.org/w/api.php?${params}`, {
    signal: AbortSignal.timeout(8000)
  })
    .then(response => {
      if (!response.ok) throw new Error('Image search unavailable')
      return response.json()
    })
    .then(payload => {
      const candidates = Object.values(payload?.query?.pages || {}).map(page => {
        const info = page.imageinfo?.[0]
        const metadata = info?.extmetadata || {}
        const license = safeImageText(metadata.LicenseShortName?.value)
        if (!info?.thumburl || !hasReusableLicense(license)) return null

        const title = safeImageText(page.title).replace(/^File:/i, '').replace(/[_-]+/g, ' ').toLowerCase()
        const titleTokens = new Set(imageNameTokens(title))
        if (!requiredTokens.every(token => titleTokens.has(token))) return null

        return {
          src: info.thumburl,
          filePage: info.descriptionurl || `https://commons.wikimedia.org/wiki/${encodeURIComponent(page.title || '')}`,
          author: safeImageText(metadata.Artist?.value || metadata.Credit?.value) || 'Wikimedia Commons contributor',
          license
        }
      }).filter(Boolean)
      if (!candidates.length) return null
      candidates.sort((left, right) => left.filePage.localeCompare(right.filePage))
      const hash = [...cacheKey].reduce((sum, character) => sum + character.charCodeAt(0), 0)
      return candidates[hash % candidates.length]
    })
    .catch(() => null)

  commonsImageCache.set(cacheKey, request)
  return request
}

const illustrationCategories = [
  { key: 'south-indian', label: 'South Indian', symbol: '\uD83E\uDD5E', hue: 42, terms: ['dosa', 'idli', 'uttapam', 'sambar', 'rasam', 'south indian'] },
  { key: 'chinese', label: 'Chinese', symbol: '\uD83C\uDF5C', hue: 24, terms: ['noodle', 'manchurian', 'fried rice', 'spring roll', 'chinese'] },
  { key: 'dessert', label: 'Dessert', symbol: '\uD83C\uDF70', hue: 335, terms: ['dessert', 'cake', 'ice cream', 'rasmalai', 'gulab jamun', 'sweet', 'pastry'] },
  { key: 'beverage', label: 'Beverage', symbol: '\u2615', hue: 190, terms: ['drink', 'juice', 'coffee', 'tea', 'lassi', 'shake', 'beverage'] },
  { key: 'snack', label: 'Indian snack', symbol: '\uD83E\uDDC6', hue: 28, terms: ['snack', 'chaat', 'vada pav', 'pani puri', 'bhel', 'samosa', 'dabeli', 'street food'] },
  { key: 'north-indian', label: 'North Indian', symbol: '\uD83E\uDD57', hue: 78, terms: ['north indian', 'paneer', 'biryani', 'curry', 'thali', 'masala'] },
  { key: 'meal', label: 'Indian meal', symbol: '\uD83C\uDF71', hue: 112, terms: ['indian', 'main course', 'meal', 'rice', 'roti'] }
]

function getIllustrationCategory(name, cuisine) {
  const text = `${name || ''} ${cuisine || ''}`.toLowerCase()
  return illustrationCategories.find(category => category.terms.some(term => text.includes(term)))
    || { key: 'menu', label: cuisine || 'Menu', symbol: '\uD83C\uDF7D', hue: 130, terms: [] }
}

function FoodIllustration({ name, cuisine, kind = 'dish', loading = false, tone = '' }) {
  const category = getIllustrationCategory(name, cuisine)
  const variation = imageNameTokens(name || cuisine).reduce((sum, token) => sum + token.charCodeAt(0), 0) % 18
  const label = kind === 'restaurant' ? `${category.label} cuisine illustration` : `${category.label} dish illustration`
  return (
    <div
      className={`image-placeholder illustration-${category.key} ${tone}`}
      style={{ '--illustration-hue': `${category.hue + variation}` }}
      role="img"
      aria-label={`${label}; not an actual ${kind === 'restaurant' ? 'restaurant' : 'dish'} photograph`}
    >
      <span className="illustration-symbol" aria-hidden="true">{category.symbol}</span>
      <small>{loading ? 'Looking for an exact dish photo' : label}</small>
    </div>
  )
}

function ResolvedFoodImage({ cacheKey, dishName, cuisine, alt, tone = 'dish' }) {
  const [imageState, setImageState] = useState({ key: '', asset: null, failed: false })
  const isCurrent = imageState.key === cacheKey
  const asset = isCurrent ? imageState.asset : null
  const imageFailed = isCurrent && imageState.failed

  useEffect(() => {
    let active = true
    findCommonsImage(cacheKey, dishName, cuisine).then(result => {
      if (active) setImageState({ key: cacheKey, asset: result, failed: false })
    })
    return () => { active = false }
  }, [cacheKey, dishName, cuisine])

  return asset && !imageFailed ? (
    <img src={asset.src} alt={alt} loading="lazy" referrerPolicy="no-referrer"
      onError={() => {
        failedCommonsImageKeys.add(cacheKey)
        commonsImageCache.set(cacheKey, Promise.resolve(null))
        window.dispatchEvent(new CustomEvent('twiggy:commons-image-failed', { detail: cacheKey }))
        setImageState(current => current.key === cacheKey ? { ...current, failed: true } : current)
      }} />
  ) : (
    <FoodIllustration name={dishName} cuisine={cuisine} loading={!isCurrent} tone={tone} />
  )
}

function ImageCredit({ cacheKey, dishName, cuisine }) {
  const [imageState, setImageState] = useState({ key: '', asset: null, failed: false })
  const asset = imageState.key === cacheKey && !imageState.failed ? imageState.asset : null
  useEffect(() => {
    let active = true
    const onImageFailure = event => {
      if (event.detail === cacheKey) setImageState(current => ({ ...current, failed: true }))
    }
    window.addEventListener('twiggy:commons-image-failed', onImageFailure)
    findCommonsImage(cacheKey, dishName, cuisine).then(result => {
      if (active) setImageState({ key: cacheKey, asset: result, failed: failedCommonsImageKeys.has(cacheKey) })
    })
    return () => {
      active = false
      window.removeEventListener('twiggy:commons-image-failed', onImageFailure)
    }
  }, [cacheKey, dishName, cuisine])
  if (!asset) return null
  return (
    <a className="image-credit" href={asset.filePage} target="_blank" rel="noreferrer"
      onClick={event => event.stopPropagation()} title={`Image by ${asset.author}; ${asset.license}`}>
      {'Photo credit \u00B7 '}{asset.author}{' \u00B7 '}{asset.license}
    </a>
  )
}

function canApplyOrderHistoryResponse(requestId, activeRequestId, requestToken, activeToken) {
  return Boolean(requestToken)
    && requestId === activeRequestId
    && requestToken === activeToken
}

function dishType(dish) {
  const type = String(dish?.veg_type || '').trim().toLowerCase()
  if (type === 'veg') return { label: 'Vegetarian', className: 'veg' }
  if (type === 'nonveg') return { label: 'Non-vegetarian', className: 'nonveg' }
  if (type === 'egg') return { label: 'Contains egg', className: 'egg' }
  return { label: 'Food type unavailable', className: 'unknown' }
}

function App() {
  const [token, setToken] = useState(localStorage.getItem('twiggy_token') || '')
  const [mode, setMode] = useState('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [name, setName] = useState('')
  const [city, setCity] = useState('Pune')
  const [browseCity, setBrowseCity] = useState('Pune')
  const [diet, setDiet] = useState('veg')
  const [budget, setBudget] = useState(500)
  const [allergens, setAllergens] = useState('')
  const [user, setUser] = useState(null)

  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [cart, setCart] = useState([])
  const [cartTotal, setCartTotal] = useState(0)
  const [orderHistory, setOrderHistory] = useState([])
  const [orderHistoryLoading, setOrderHistoryLoading] = useState(false)
  const [orderHistoryError, setOrderHistoryError] = useState('')
  const orderHistoryRequestId = useRef(0)
  const [tools, setTools] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const [restaurants, setRestaurants] = useState([])
  const [dishes, setDishes] = useState([])
  const [selectedRestaurant, setSelectedRestaurant] = useState(null)
  const [selectedDish, setSelectedDish] = useState(null)
  const [addingDishIds, setAddingDishIds] = useState(() => new Set())
  const [restaurantMenu, setRestaurantMenu] = useState([])
  const [dataLoading, setDataLoading] = useState(false)
  const [dataError, setDataError] = useState('')
  const [search, setSearch] = useState('')
  const [activeCuisine, setActiveCuisine] = useState('All')
  const [activeSection, setActiveSection] = useState('home')
  const [assistantOpen, setAssistantOpen] = useState(false)
  const [vegOnly, setVegOnly] = useState(true)
  const [progressStep, setProgressStep] = useState(0)
  const restaurantSectionRef = useRef(null)
  const dishesSectionRef = useRef(null)

  useEffect(() => {
    if (!loading) return undefined
    const timer = window.setInterval(() => {
      setProgressStep(step => (step + 1) % AGENT_PROGRESS_MESSAGES.length)
    }, 1600)
    return () => window.clearInterval(timer)
  }, [loading])

  const apiRequest = useCallback(async (path, options = {}, authToken = token) => {
    const response = await fetch(`${API}${path}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
        ...options.headers
      }
    })
    let data
    try { data = await response.json() } catch { data = {} }
    if (!response.ok) {
      const detail = data.detail
      const message = (typeof detail === 'string' ? detail : detail?.message)
        || data.error?.message
        || 'Request failed'
      const error = new Error(message)
      error.status = response.status
      error.data = data
      throw error
    }
    return data
  }, [token])

  const loadCart = useCallback(async (authToken = token) => {
    try {
      const data = await apiRequest('/api/cart', {}, authToken)
      setCart(data.cart || [])
      setCartTotal(Number(data.total_price) || 0)
      return true
    } catch {
      // Keep the last known cart if a refresh fails; an upstream error must not
      // make a successfully updated server-side cart look empty.
      return false
    }
  }, [apiRequest, token])

  async function changeCartQuantity(dishId, quantity) {
    if (quantity < 1) return
    setDataError('')
    try {
      await apiRequest(`/api/cart/${encodeURIComponent(dishId)}`, {
        method: 'PUT',
        body: JSON.stringify({ quantity, exclude_allergens: [] })
      })
      if (!(await loadCart())) {
        setDataError('The cart update was accepted, but its latest state could not be refreshed. Open Cart before retrying.')
      }
    } catch (err) {
      setDataError(err.message || 'Could not update this cart item.')
    }
  }

  async function removeCartItem(dishId) {
    setDataError('')
    try {
      await apiRequest(`/api/cart/${encodeURIComponent(dishId)}`, {
        method: 'DELETE'
      })
      if (!(await loadCart())) {
        setDataError('The cart update was accepted, but its latest state could not be refreshed. Open Cart before retrying.')
      }
    } catch (err) {
      setDataError(err.message || 'Could not remove this cart item.')
    }
  }

  const loadStoreData = useCallback(async () => {
    setDataLoading(true)
    setDataError('')
    try {
      const [restaurantData, firstDishPage] = await Promise.all([
        apiRequest('/api/restaurants'),
        apiRequest('/api/dishes?skip=0&limit=100')
      ])
      const pageCount = Math.ceil((Number(firstDishPage.total) || 0) / 100)
      const remainingPages = await Promise.all(
        Array.from({ length: Math.max(0, pageCount - 1) }, (_, index) =>
          apiRequest(`/api/dishes?skip=${(index + 1) * 100}&limit=100`)
        )
      )
      const dishData = [firstDishPage, ...remainingPages]
      setRestaurants(Array.isArray(restaurantData) ? restaurantData : restaurantData.items || [])
      setDishes(dishData.flatMap(page => page.items || []))
    } catch (err) {
      setDataError(err.message || 'Could not load food data.')
    } finally {
      setDataLoading(false)
    }
  }, [apiRequest])

  const loadUser = useCallback(async (authToken = token) => {
    try {
      const data = await apiRequest('/api/auth/me', {}, authToken)
      setUser(data)
      setCity(data.city || 'Pune')
      setBrowseCity(CITY_OPTIONS.includes(data.city) ? data.city : 'Pune')
      setDiet(data.diet || 'veg')
      setBudget(data.budget || 500)
      setVegOnly(['veg', 'jain'].includes(String(data.diet || '').toLowerCase()))
      await Promise.all([loadCart(authToken), loadStoreData()])
    } catch {
      orderHistoryRequestId.current += 1
      localStorage.removeItem('twiggy_token')
      setToken('')
      setUser(null)
      setOrderHistory([])
      setOrderHistoryLoading(false)
      setOrderHistoryError('')
      setActiveSection('home')
    }
  }, [apiRequest, loadCart, loadStoreData, token])

  useEffect(() => {
    if (!token) return undefined
    const timer = window.setTimeout(() => {
      void loadUser(token)
    }, 0)
    return () => window.clearTimeout(timer)
  }, [token, loadUser])

  async function handleAuth(event) {
    event.preventDefault()
    setError('')
    setLoading(true)
    try {
      if (mode === 'signup') {
        await apiRequest('/api/auth/signup', {
          method: 'POST',
          body: JSON.stringify({
            name, email, password, city, diet, budget: Number(budget),
            allergens: allergens.split(',').map(x => x.trim()).filter(Boolean)
          })
        }, '')
      }
      const data = await apiRequest('/api/auth/login', {
        method: 'POST',
        body: JSON.stringify({ email, password })
      }, '')
      orderHistoryRequestId.current += 1
      setOrderHistory([])
      setOrderHistoryLoading(false)
      setOrderHistoryError('')
      setActiveSection('home')
      localStorage.setItem('twiggy_token', data.token)
      setToken(data.token)
      setUser({
        name: data.name, user_id: data.user_id, city, diet,
        budget: Number(budget)
      })
      setBrowseCity(CITY_OPTIONS.includes(city) ? city : 'Pune')
      setVegOnly(['veg', 'jain'].includes(String(diet).toLowerCase()))
      setMessages([{
        role: 'assistant',
        content: `Welcome to Twiggy Genie, ${data.name}! What would you like to eat today?`
      }])
    } catch (err) {
      setError(String(err.message || err))
    } finally {
      setLoading(false)
    }
  }

  async function sendMessage(event) {
    event?.preventDefault()
    const message = input.trim()
    if (!message || loading) return
    const updated = [...messages, { role: 'user', content: message }]
    setMessages(updated)
    setInput('')
    setError('')
    setProgressStep(0)
    setLoading(true)
    setTools([])
    setAssistantOpen(true)
    try {
      const history = messages.map(item => ({ role: item.role, content: item.content }))
      const data = await apiRequest('/api/agent/chat', {
        method: 'POST',
        body: JSON.stringify({ message, history })
      })
      setMessages([...updated, {
        role: 'assistant',
        content: data.reply || 'I could not generate a response.'
      }])
      setTools(data.tool_calls || [])
      await loadCart()
    } catch (err) {
      if (typeof err.data?.reply === 'string') {
        setMessages([...updated, { role: 'assistant', content: err.data.reply }])
        setTools(err.data.tool_calls || [])
        setError('')
      } else {
        setError(String(err.message || err))
      }
    } finally {
      setLoading(false)
    }
  }

  function askTwiggy(message) {
    setInput(message)
    setAssistantOpen(true)
    setActiveSection('assistant')
    window.setTimeout(() => document.querySelector('.assistant-input input')?.focus(), 60)
  }

  async function addDishToCart(dishId) {
    if (addingDishIds.has(dishId)) return
    setDataError('')
    setAddingDishIds(current => new Set(current).add(dishId))
    try {
      await apiRequest(`/api/cart/add?dish_id=${encodeURIComponent(dishId)}&quantity=1`, {
        method: 'POST'
      })
      if (!(await loadCart())) {
        setDataError('The item was added, but the latest cart could not be refreshed. Open Cart before trying again.')
      }
    } catch (err) {
      setDataError(err.message || 'Could not add this dish to your cart.')
    } finally {
      setAddingDishIds(current => {
        const next = new Set(current)
        next.delete(dishId)
        return next
      })
    }
  }

  function openDish(dish) {
    const matchingDish = dishes.find(item => item.id === dish.id)
      || restaurantMenu.find(item => item.id === dish.id)
      || dish
    setSelectedDish(matchingDish)
    setSelectedRestaurant(null)
    setActiveSection('dish')
    setAssistantOpen(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  function showRestaurants() {
    setActiveSection('home')
    setAssistantOpen(false)
    window.setTimeout(() => restaurantSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 0)
  }

  function showCart() {
    setAssistantOpen(false)
    setActiveSection('cart')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  async function showOrderHistory() {
    const requestId = ++orderHistoryRequestId.current
    const requestToken = token
    const isCurrentRequest = () => canApplyOrderHistoryResponse(
      requestId,
      orderHistoryRequestId.current,
      requestToken,
      localStorage.getItem('twiggy_token')
    )

    setAssistantOpen(false)
    setActiveSection('orders')
    setOrderHistoryLoading(true)
    setOrderHistoryError('')
    window.scrollTo({ top: 0, behavior: 'smooth' })
    try {
      const data = await apiRequest('/api/orders', {}, requestToken)
      if (isCurrentRequest()) {
        setOrderHistory(Array.isArray(data.orders) ? data.orders : [])
      }
    } catch (err) {
      if (isCurrentRequest()) {
        setOrderHistoryError(err.message || 'We could not load your order history. Please try again.')
      }
    } finally {
      if (requestId === orderHistoryRequestId.current) {
        setOrderHistoryLoading(false)
      }
    }
  }

  function showDishes() {
    setAssistantOpen(false)
    if (selectedRestaurant) {
      setActiveSection('menu')
      window.scrollTo({ top: 0, behavior: 'smooth' })
      return
    }
    setActiveSection('home')
    window.setTimeout(() => dishesSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 0)
  }

  async function openRestaurant(restaurant) {
    setSelectedRestaurant(restaurant)
    setRestaurantMenu([])
    setActiveSection('menu')
    setDataLoading(true)
    try {
      const data = await apiRequest(`/api/restaurants/${encodeURIComponent(restaurant.id)}/menu`)
      setRestaurantMenu(Array.isArray(data) ? data : data.items || data.menu || [])
    } catch (err) {
      setDataError(err.message || 'Could not load this restaurant menu.')
    } finally {
      setDataLoading(false)
    }
  }

  function changeBrowseCity(nextCity) {
    setBrowseCity(nextCity)
    setActiveCuisine('All')
    setSelectedRestaurant(null)
    setRestaurantMenu([])
    setActiveSection('home')
  }

  function logout() {
    orderHistoryRequestId.current += 1
    localStorage.removeItem('twiggy_token')
    setToken('')
    setUser(null)
    setMessages([])
    setCart([])
    setCartTotal(0)
    setOrderHistory([])
    setOrderHistoryLoading(false)
    setOrderHistoryError('')
    setActiveSection('home')
    setTools([])
    setRestaurants([])
    setDishes([])
    setSelectedRestaurant(null)
    setRestaurantMenu([])
  }

  const userCity = browseCity
  const cityRestaurants = useMemo(() => restaurants.filter(r =>
    String(r.city || '').toLowerCase() === String(userCity || '').toLowerCase()
  ), [restaurants, userCity])

  const cuisines = useMemo(() => [
    'All', ...new Set(cityRestaurants.map(r => r.cuisine).filter(Boolean))
  ], [cityRestaurants])

  const filteredRestaurants = useMemo(() => cityRestaurants.filter(r => {
    const query = search.toLowerCase()
    const matchesSearch = !query || `${r.name} ${r.cuisine} ${r.city}`.toLowerCase().includes(query)
    return matchesSearch && (activeCuisine === 'All' || r.cuisine === activeCuisine)
  }), [cityRestaurants, search, activeCuisine])

  const cityDishes = useMemo(() => {
    const ids = new Set(cityRestaurants.map(r => r.id))
    return dishes.filter(d => ids.has(d.restaurant_id))
  }, [dishes, cityRestaurants])

  const visibleDishes = useMemo(() => {
    let list = cityDishes
    if (vegOnly) list = list.filter(d => String(d.veg_type || '').trim().toLowerCase() === 'veg')
    if (search) list = list.filter(d => String(d.name || '').toLowerCase().includes(search.toLowerCase()))
    return list.slice(0, search ? 12 : 8)
  }, [cityDishes, search, vegOnly])

  const menuDishes = useMemo(() => vegOnly
    ? restaurantMenu.filter(d => String(d.veg_type || '').trim().toLowerCase() === 'veg')
    : restaurantMenu, [restaurantMenu, vegOnly])

  function dishCard(dish, restaurant) {
    const type = dishType(dish)
    const cuisine = restaurant?.cuisine || ''
    return (
      <article className="dish-card" key={dish.id}>
        <button
          type="button"
          className="dish-card-main"
          onClick={() => openDish(dish)}
          aria-label={`View details for ${dish.name || 'dish'}`}
        >
          <div className={`dish-art ${type.className}`}>
            <ResolvedFoodImage
              cacheKey={`dish:${dish.id}`}
              dishName={dish.name}
              cuisine={cuisine}
              alt={dish.name || 'Food dish'}
              tone={type.className}
            />
            <span className={`food-mark ${type.className}`} aria-label={type.label} title={type.label}>
              {type.className === 'veg' ? 'V' : type.className === 'nonveg' ? 'N' : type.className === 'egg' ? 'E' : '?'}
            </span>
          </div>
          <div className="dish-info">
            <div className="dish-name-row">
              <h3>{dish.name || 'Unnamed dish'}</h3>
              <span className={`food-indicator ${type.className}`} aria-label={type.label} title={type.label} />
            </div>
            <p className="dish-restaurant">{restaurant?.name || 'Restaurant name unavailable'} · {type.label}</p>
            <div className="dish-meta">
              {dish.rating != null && <span>★ {dish.rating}</span>}
              {dish.prep_minutes != null && <span>{dish.prep_minutes} min prep</span>}
              {dish.jain_friendly && <span>Jain friendly</span>}
            </div>
            <div className="dish-price-row"><strong>{currency(dish.price)}</strong><span>View details →</span></div>
          </div>
        </button>
        <ImageCredit cacheKey={`dish:${dish.id}`} dishName={dish.name} cuisine={cuisine} />
        <div className="dish-card-actions">
          <button
            type="button"
            className="dish-add-button"
            disabled={addingDishIds.has(dish.id)}
            onClick={() => addDishToCart(dish.id)}
          >
            {addingDishIds.has(dish.id) ? 'Adding…' : 'Add to cart'}
            <span aria-hidden="true">+</span>
          </button>
        </div>
      </article>
    )
  }

  if (!token || !user) {
    return (
      <main className="auth-page">
        <section className="auth-visual">
          <a className="brand auth-brand" href="#"><span className="brand-symbol">T</span><span>Twiggy Genie</span></a>
          <div className="auth-visual-content">
            <span className="eyebrow">YOUR PERSONAL FOOD ASSISTANT</span>
            <h1>Good food.<br /><em>Smart choices.</em></h1>
            <p>Discover food, explore menus and place orders through a smarter AI-powered experience.</p>
            <div className="auth-points"><span>✦</span> Personalized food discovery</div>
            <div className="auth-points"><span>✦</span> Intelligent ordering with MCP</div>
            <div className="auth-points"><span>✦</span> Your budget and food preferences</div>
          </div>
          <span className="auth-footer">A smarter way to satisfy your cravings.</span>
        </section>
        <section className="auth-form-side">
          <div className="auth-card">
            <div className="mobile-brand"><span className="brand-symbol">T</span> Twiggy Genie</div>
            <span className="eyebrow">WELCOME TO TWIGGY</span>
            <h2>{mode === 'login' ? 'Welcome back' : 'Create your account'}</h2>
            <p className="auth-subtitle">{mode === 'login' ? 'Sign in to continue your food journey.' : 'Set up your profile and start exploring.'}</p>
            <div className="auth-tabs">
              <button className={mode === 'login' ? 'active' : ''} onClick={() => setMode('login')}>Login</button>
              <button className={mode === 'signup' ? 'active' : ''} onClick={() => setMode('signup')}>Create account</button>
            </div>
            <form onSubmit={handleAuth}>
              {mode === 'signup' && <>
                <label>Full name</label><input value={name} onChange={e => setName(e.target.value)} placeholder="Your name" required />
                <label>City</label><input value={city} onChange={e => setCity(e.target.value)} placeholder="Your city" required />
                <label>Food preference</label><select value={diet} onChange={e => setDiet(e.target.value)}>
                  <option value="veg">Vegetarian</option><option value="jain">Jain</option><option value="eggetarian">Eggetarian</option><option value="nonveg">Non-vegetarian</option>
                </select>
                <label>Budget (₹)</label><input type="number" min="1" value={budget} onChange={e => setBudget(e.target.value)} required />
                <label>Allergens (comma separated)</label><input value={allergens} onChange={e => setAllergens(e.target.value)} placeholder="Peanuts, dairy" />
              </>}
              <label>Email address</label><input type="email" value={email} onChange={e => setEmail(e.target.value)} placeholder="you@example.com" required />
              <label>Password</label><input type="password" value={password} onChange={e => setPassword(e.target.value)} placeholder="Enter your password" minLength="8" required />
              {error && <p className="error-message">{error}</p>}
              <button className="primary-button" disabled={loading}>{loading ? 'Please wait...' : mode === 'login' ? 'Sign in' : 'Create account'} <span>→</span></button>
            </form>
            <p className="auth-terms">Your food preferences and ordering experience, all in one place.</p>
          </div>
        </section>
      </main>
    )
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#home" onClick={() => setActiveSection('home')}>
          <span className="brand-symbol">T</span><span className="brand-copy"><strong>Twiggy Genie</strong><small>THE SMART FOOD EXPERIENCE</small></span>
        </a>
        <nav className="main-nav">
          <button className={activeSection === 'home' ? 'nav-active' : ''} onClick={showRestaurants}>Discover</button>
          <button className={activeSection === 'menu' || activeSection === 'dish' ? 'nav-active' : ''} onClick={showDishes}>Explore menu</button>
          <button className={activeSection === 'assistant' ? 'nav-active' : ''} onClick={() => { setAssistantOpen(true); setActiveSection('assistant') }}>AI assistant</button>
          <button className={activeSection === 'orders' ? 'nav-active' : ''} onClick={showOrderHistory}>Order History</button>
        </nav>
        <div className="topbar-actions">
          <button
            className={`cart-shortcut ${activeSection === 'cart' ? 'nav-active' : ''}`}
            onClick={showCart}
          >♧ Cart <b>{cart.length}</b></button>
          <div className="user-menu"><span className="user-avatar">{(user.name || 'U').charAt(0).toUpperCase()}</span><span className="user-name">{user.name || 'User'}</span><button className="logout-button" onClick={logout}>Logout</button></div>
        </div>
      </header>

      <nav className="mobile-nav">
        <button className={activeSection === 'home' ? 'nav-active' : ''} onClick={showRestaurants}>⌂<span>Discover</span></button>
        <button className={activeSection === 'menu' || activeSection === 'dish' ? 'nav-active' : ''} onClick={showDishes}>▤<span>Menu</span></button>
        <button className={activeSection === 'assistant' ? 'nav-active' : ''} onClick={() => { setAssistantOpen(true); setActiveSection('assistant') }}>✦<span>Assistant</span></button>
        <button className={activeSection === 'orders' ? 'nav-active' : ''} onClick={showOrderHistory} aria-label="Order History">▤<span>Orders</span></button>
        <button className={activeSection === 'cart' ? 'nav-active' : ''} onClick={showCart}>♧<span>Cart ({cart.length})</span></button>
      </nav>

      <div className="store-container">
        {activeSection !== 'cart' && activeSection !== 'orders' && <section className="hero-section">
          <div className="hero-content">
            <span className="eyebrow hero-eyebrow"><span className="status-dot" /> YOUR AI-POWERED FOOD COMPANION</span>
            <h1>Cravings meet<br /><em>intelligence.</em></h1>
            <p>Discover restaurants, explore real menus and let your AI assistant handle the ordering.</p>
            <div className="hero-search"><span>⌕</span><input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search restaurants or dishes..." /><button onClick={showRestaurants}>Search</button></div>
            <div className="hero-meta">
              <label className="city-picker">
                <span aria-hidden="true">⌖</span>
                <select aria-label="Select browsing city" value={browseCity} onChange={event => changeBrowseCity(event.target.value)}>
                  {CITY_OPTIONS.map(cityOption => <option key={cityOption} value={cityOption}>{cityOption}</option>)}
                </select>
              </label>
              <span>•</span><span>{vegOnly ? 'Veg Preference' : `${user.diet || diet} preference`}</span>
              <span>•</span><span>Budget {currency(user.budget || budget)}</span>
            </div>
          </div>
          <div className="hero-food-photo" aria-hidden="true">
            <img src="https://images.unsplash.com/photo-1565557623262-b51c2513a641?auto=format&fit=crop&w=1400&q=90" alt="" />
            <span className="hero-food-tag">Eat<br /><em>better.</em></span>
          </div>
        </section>}

        {dataError && <div className="store-alert">{dataError}<button onClick={loadStoreData}>Retry</button></div>}

        {activeSection === 'dish' && selectedDish ? (
          <section className="content-section dish-detail-page">
            <button className="outline-button dish-back-button" onClick={showDishes}>← Back to dishes</button>
            <article className="dish-detail-card">
              <div className={`dish-detail-art ${dishType(selectedDish).className}`}>
                <ResolvedFoodImage
                  cacheKey={`dish:${selectedDish.id}`}
                  dishName={selectedDish.name}
                  cuisine={restaurants.find(item => item.id === selectedDish.restaurant_id)?.cuisine || ''}
                  alt={selectedDish.name || 'Food dish'}
                  tone={dishType(selectedDish).className}
                />
                <ImageCredit
                  cacheKey={`dish:${selectedDish.id}`}
                  dishName={selectedDish.name}
                  cuisine={restaurants.find(item => item.id === selectedDish.restaurant_id)?.cuisine || ''}
                />
              </div>
              <div className="dish-detail-copy">
                <span className={`dish-type-pill ${dishType(selectedDish).className}`}>
                  <span className={`food-indicator ${dishType(selectedDish).className}`} />
                  {dishType(selectedDish).label}
                </span>
                <p className="eyebrow">DISH {selectedDish.id}</p>
                <h2>{selectedDish.name || 'Unnamed dish'}</h2>
                <p className="dish-detail-restaurant">
                  From {restaurants.find(item => item.id === selectedDish.restaurant_id)?.name || 'restaurant details unavailable'}
                </p>
                <p className="dish-detail-description">
                  {selectedDish.description || 'No description was provided in the supplied menu data.'}
                </p>
                <div className="dish-detail-meta">
                  {selectedDish.rating != null && <span>★ {selectedDish.rating} rating</span>}
                  {selectedDish.prep_minutes != null && <span>{selectedDish.prep_minutes} min prep</span>}
                  {selectedDish.spice_level != null && <span>Spice level {selectedDish.spice_level}/5</span>}
                  {selectedDish.jain_friendly && <span>Jain friendly</span>}
                </div>
                <div className="dish-detail-actions">
                  <strong>{currency(selectedDish.price)}</strong>
                  <button
                    className="primary-button"
                    disabled={addingDishIds.has(selectedDish.id)}
                    onClick={() => addDishToCart(selectedDish.id)}
                  >
                    {addingDishIds.has(selectedDish.id) ? 'Adding…' : 'Add to cart'}
                  </button>
                </div>
              </div>
            </article>
          </section>
        ) : activeSection === 'cart' ? (
          <section className="content-section cart-page">
            <div className="section-heading">
              <div><span className="eyebrow">YOUR ORDER</span><h2>Your cart</h2><p>Review quantities and totals before checkout.</p></div>
              <span className="result-count">{cart.length} {cart.length === 1 ? 'item' : 'items'}</span>
            </div>
            {cart.length ? (
              <>
                <div className="cart-items">
                  {cart.map(item => (
                    <article className="cart-row" key={item.dish_id}>
                      <div className="cart-item-description">
                        <h3>{item.name}</h3>
                        <span>{currency(item.price)} each</span>
                      </div>
                      <div className="cart-quantity" aria-label={`Quantity for ${item.name}`}>
                        <button aria-label={`Decrease ${item.name} quantity`} disabled={item.quantity <= 1} onClick={() => changeCartQuantity(item.dish_id, item.quantity - 1)}>−</button>
                        <span>{item.quantity}</span>
                        <button aria-label={`Increase ${item.name} quantity`} onClick={() => changeCartQuantity(item.dish_id, item.quantity + 1)}>+</button>
                      </div>
                      <strong className="cart-item-total">{currency(item.item_total ?? item.price * item.quantity)}</strong>
                      <button className="cart-remove" onClick={() => removeCartItem(item.dish_id)}>Remove</button>
                    </article>
                  ))}
                </div>
                <div className="cart-summary">
                  <span>Cart total</span><strong>{currency(cartTotal)}</strong>
                  <button className="primary-button" onClick={() => askTwiggy('Show me the final order preview')}>Continue to checkout <span>→</span></button>
                </div>
              </>
            ) : (
              <div className="empty-state"><span>♧</span><h3>Your cart is empty</h3><p>Add an item from a restaurant menu to get started.</p><button onClick={() => setActiveSection('home')}>Explore restaurants</button></div>
            )}
          </section>
        ) : activeSection === 'orders' ? (
          <section className="content-section order-history-page">
            <div className="section-heading">
              <div><span className="eyebrow">YOUR ACCOUNT</span><h2>Order History</h2><p>Review your past orders and their current status.</p></div>
              <span className="result-count">{orderHistory.length} {orderHistory.length === 1 ? 'order' : 'orders'}</span>
            </div>
            {orderHistoryLoading ? (
              <div className="loading-state">Loading your order history...</div>
            ) : orderHistoryError ? (
              <div className="store-alert" role="alert">
                {orderHistoryError}
                <button type="button" onClick={showOrderHistory}>Try again</button>
              </div>
            ) : orderHistory.length ? (
              <div className="order-history-list">
                {orderHistory.map(order => (
                  <article className="order-history-card" key={order.order_id}>
                    <div className="order-history-header">
                      <div>
                        <span className="eyebrow">ORDER</span>
                        <h3>{order.order_id}</h3>
                      </div>
                      <span className="order-history-status">{order.status || 'Status unavailable'}</span>
                    </div>
                    <p className="order-history-date">
                      {order.created_at && !Number.isNaN(new Date(order.created_at).getTime())
                        ? new Date(order.created_at).toLocaleString()
                        : 'Date unavailable'}
                    </p>
                    <ul className="order-history-items">
                      {(Array.isArray(order.items) ? order.items : []).map((item, index) => (
                        <li key={item.dish_id || `${item.name || 'item'}-${index}`}>
                          <span>{item.name || 'Order item'} × {item.quantity || 1}</span>
                          <strong>{currency(item.item_total ?? (Number(item.price) || 0) * (Number(item.quantity) || 1))}</strong>
                        </li>
                      ))}
                    </ul>
                    <div className="order-history-total">
                      <span>Total</span>
                      <strong>{currency(order.total_price)}</strong>
                    </div>
                  </article>
                ))}
              </div>
            ) : (
              <div className="empty-state">
                <span>▤</span>
                <h3>No orders yet</h3>
                <p>Your completed orders will appear here.</p>
                <button type="button" onClick={showRestaurants}>Explore restaurants</button>
              </div>
            )}
          </section>
        ) : activeSection === 'menu' && selectedRestaurant ? (
          <section className="content-section">
            <div className="section-heading"><div><span className="eyebrow">RESTAURANT MENU</span><h2>{selectedRestaurant.name}</h2><p>{selectedRestaurant.cuisine || 'Cuisine not specified'} · {selectedRestaurant.city}</p></div><button className="outline-button" onClick={() => setActiveSection('home')}>← Back to discover</button></div>
            <div className="restaurant-detail-strip"><span>★ {selectedRestaurant.rating ?? 'Rating unavailable'}</span><span>{selectedRestaurant.is_open ? 'Currently open' : 'Currently closed'}</span><span>{selectedRestaurant.price_band || 'Price band unavailable'}</span><span>{selectedRestaurant.open_hours || 'Hours unavailable'}</span></div>
            {dataLoading ? <div className="loading-state">Loading menu...</div> : menuDishes.length ? <div className="dish-grid">{menuDishes.map(d => dishCard(d, selectedRestaurant))}</div> : <div className="empty-state"><span>✦</span><h3>{vegOnly && restaurantMenu.length ? 'No vegetarian dishes in this menu' : 'No dishes available'}</h3><p>{vegOnly && restaurantMenu.length ? 'There are no vegetarian dishes in this menu. Turn Veg only off to see all menu items.' : 'This restaurant has not returned any menu items yet. Please try again later.'}</p></div>}
          </section>
        ) : (
          <>
            <section className="content-section" ref={restaurantSectionRef} id="discover-restaurants">
              <div className="section-heading"><div><span className="eyebrow">CURATED FOR YOUR CITY</span><h2>Discover restaurants</h2><p>Explore restaurants available in {userCity}.</p></div><span className="result-count">{filteredRestaurants.length} restaurants</span></div>
              <div className="filter-row"><div className="cuisine-filters">{cuisines.map(c => <button key={c} className={activeCuisine === c ? 'filter-active' : ''} onClick={() => setActiveCuisine(c)}>{c}</button>)}</div><button className={`veg-toggle ${vegOnly ? 'selected' : ''}`} onClick={() => setVegOnly(v => !v)}><span className="food-indicator" /> Veg only <b>{vegOnly ? 'ON' : 'OFF'}</b></button></div>
              {dataLoading ? <div className="loading-state">Loading restaurant data...</div> : filteredRestaurants.length ? <div className="restaurant-grid">{filteredRestaurants.slice(0, 8).map(r => <article className="restaurant-card" key={r.id}>
                <div className="restaurant-visual">
                  <FoodIllustration name={r.name} cuisine={r.cuisine} kind="restaurant" tone="restaurant" />
                  <span className="restaurant-city">{r.city}</span>
                  <span className="restaurant-code">{r.id}</span>
                </div>
                <div className="restaurant-info"><div className="restaurant-title-row"><h3>{r.name}</h3>{r.rating != null && <span className="rating-pill">★ {r.rating}</span>}</div><p>{r.cuisine || 'Cuisine not specified'}</p><div className="restaurant-meta"><span>{r.price_band || 'Price unavailable'}</span><span className={r.is_open ? 'open-label' : 'availability-label'}>{r.is_open ? '● Open now' : '● Currently closed'}</span></div>
                  <button className={`restaurant-button ${r.is_open ? '' : 'closed'}`} onClick={() => openRestaurant(r)}>{r.is_open ? 'Explore menu' : 'View menu · currently closed'} <span>→</span></button>
                </div>
              </article>)}</div> : <div className="empty-state"><span>⌕</span><h3>{search ? `No restaurants match “${search}”` : 'No restaurants available'}</h3><p>{restaurants.length ? `Try another restaurant name or cuisine in ${userCity}.` : 'Restaurant data is not available right now.'}</p><button onClick={() => { setSearch(''); setActiveCuisine('All'); loadStoreData() }}>Reset filters</button></div>}
            </section>

            <section className="content-section dishes-section" ref={dishesSectionRef} id="explore-dishes">
              <div className="section-heading"><div><span className="eyebrow">FROM AVAILABLE MENU DATA</span><h2>Explore dishes</h2><p>Popular picks from restaurants in {userCity}.</p></div><span className="result-count">{visibleDishes.length} dishes shown</span></div>
              {visibleDishes.length ? <div className="dish-grid">{visibleDishes.map(d => dishCard(d, cityRestaurants.find(r => r.id === d.restaurant_id)))}</div> : <div className="empty-state compact-empty"><h3>{search ? `No dishes match “${search}”` : 'No dishes available'}</h3><p>{search ? `Try another dish name in ${userCity}.` : 'Menu data is not available right now.'}</p>{search && <button onClick={() => setSearch('')}>Clear search</button>}</div>}
            </section>
          </>
        )}

        <section className="assistant-banner"><div><span className="eyebrow">MEET YOUR FOOD ASSISTANT</span><h2>Not sure what to order?</h2><p>Tell Twiggy what you're craving. It can discover, customize and help manage your order.</p></div><button onClick={() => { setAssistantOpen(true); setActiveSection('assistant') }}>Talk to Twiggy <span>→</span></button></section>
        <footer className="store-footer"><div className="footer-brand"><span className="brand-symbol">T</span><strong>Twiggy Genie</strong></div><span>Smart food discovery. Intelligent ordering.</span><span>Review your order before confirming.</span></footer>
      </div>

      <button className={`assistant-fab ${assistantOpen ? 'fab-hidden' : ''}`} onClick={() => setAssistantOpen(true)} aria-label="Open AI assistant"><span>✦</span><b>Ask Twiggy</b></button>

      {assistantOpen && <section className="assistant-panel">
        <div className="assistant-header"><div className="assistant-heading"><span className="assistant-avatar">T</span><div><strong>Twiggy Genie</strong><small><span className="status-dot" /> AI FOOD ASSISTANT</small></div></div><button className="assistant-close" onClick={() => setAssistantOpen(false)}>×</button></div>
        <div className="assistant-messages">
          {messages.length === 0 && <div className="assistant-welcome"><span>✦</span><h3>What are you craving?</h3><p>Ask me to find restaurants, explore menus or manage your food order.</p><div className="assistant-suggestions"><button onClick={() => setInput('Find vegetarian restaurants in my city')}>Find veg restaurants</button><button onClick={() => setInput('Show me popular food options')}>Explore popular food</button><button onClick={() => setInput('Show my cart')}>View my cart</button></div></div>}
          {messages.map((m, i) => <div key={i} className={`message-row ${m.role}`}><div className="message-avatar">{m.role === 'assistant' ? 'T' : 'Y'}</div><div className="message-bubble"><span className="message-label">{m.role === 'assistant' ? 'Twiggy Genie' : 'You'}</span><div className="markdown-body"><ReactMarkdown remarkPlugins={[remarkGfm]}>{String(m.content ?? '').replace(/\\n/g, '\n').replace(/\r\n/g, '\n')}</ReactMarkdown></div></div></div>)}
          {loading && <div className="typing-indicator"><span /><span /><span /> {AGENT_PROGRESS_MESSAGES[progressStep]}</div>}
        </div>
        {import.meta.env.DEV && tools.length > 0 && <details className="activity-details"><summary>Developer debug · {tools.length} tool calls</summary>{tools.map((t, i) => <details className="tool-item" key={i}><summary>{t.name}</summary><pre>{typeof t.result === 'object' ? JSON.stringify(t.result, null, 2) : String(t.result ?? '')}</pre></details>)}</details>}
        {error && <p className="error-message chat-error">{error}</p>}
        <form className="assistant-input" onSubmit={sendMessage}><input value={input} onChange={e => setInput(e.target.value)} placeholder="Ask Twiggy anything about food..." disabled={loading} /><button type="submit" disabled={loading || !input.trim()}>↑</button></form>
        <p className="assistant-note">Twiggy can make mistakes. Review your order before confirming.</p>
      </section>}
    </main>
  )
}

export default App

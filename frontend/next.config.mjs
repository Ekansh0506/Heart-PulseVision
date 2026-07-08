/** @type {import('next').NextConfig} */
const nextConfig = {
  async headers() {
    return [
      {
        source: '/(.*)',
        headers: [
            {
              key: 'Permissions-Policy',
              value: 'accelerometer=*, camera=(), geolocation=(), gyroscope=*, magnetometer=(), microphone=(), payment=(), usb=(), xr-spatial-tracking=*',
            },
        ],
      },
    ];
  },
};

export default nextConfig;
